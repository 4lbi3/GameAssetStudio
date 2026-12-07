"""Independent laptop GPU telemetry without starting a GPU workload."""

import json
from threading import Event

import pytest

from scripts import verify_laptop_gpu as verifier


def test_telemetry_only_never_contacts_backend(monkeypatch, capsys):
    def unexpected_http(*args, **kwargs):
        raise AssertionError("telemetry-only contacted ComfyUI")

    telemetry = verifier.gpu_memory_telemetry
    monkeypatch.setattr(telemetry, "nvidia_device_memory", lambda: {})
    monkeypatch.setattr(telemetry, "windows_shared_gpu_memory", lambda: {})
    monkeypatch.setattr(verifier.studio, "http_json", unexpected_http)
    monkeypatch.setattr("sys.argv", ["verify_laptop_gpu.py", "--telemetry-only", "0.01"])

    assert verifier.main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["independent_gpu_memory"]["scope"] == "local_host"
    assert "nvidia_device_memory" in result["independent_gpu_memory"]
    assert "windows_shared_gpu_memory" in result["independent_gpu_memory"]


def test_nvidia_query_is_device_wide_and_preserves_unavailable(monkeypatch):
    def run(command, **kwargs):
        assert command[0] == "nvidia-smi"
        assert "--query-gpu=uuid,name,memory.used,memory.total" in command
        return type("Result", (), {"stdout": "GPU-a, RTX A, 33, 6144\nGPU-b, RTX B, [N/A], 8192\n"})()

    telemetry = verifier.gpu_memory_telemetry
    monkeypatch.setattr(telemetry.subprocess, "run", run)
    assert telemetry.nvidia_device_memory() == {
        "GPU-a": {"name": "RTX A", "used_bytes": 33 * 1024**2, "total_bytes": 6144 * 1024**2},
        "GPU-b": {"name": "RTX B", "used_bytes": None, "total_bytes": 8192 * 1024**2},
    }


def test_sampler_records_periodic_peak_alongside_baseline_and_final(monkeypatch):
    telemetry = verifier.gpu_memory_telemetry
    active = Event()
    calls = 0

    def read_nvidia():
        nonlocal calls
        calls += 1
        if calls > 1:
            active.set()
        return {"GPU-a": {"name": "RTX A", "used_bytes": {1: 20, 2: 90}.get(calls, 30)}}

    def read_shared():
        raise OSError("counter unavailable")

    monkeypatch.setattr(telemetry, "nvidia_device_memory", read_nvidia)
    monkeypatch.setattr(telemetry, "windows_shared_gpu_memory", read_shared)

    with telemetry.GPUMemorySampler(interval=0.01) as sampler:
        assert active.wait(5)

    report = sampler.summary()
    device = report["nvidia_device_memory"]["devices"]["GPU-a"]
    assert device["baseline_bytes"] == 20
    assert device["observed_peak_bytes"] == 90
    assert device["final_bytes"] == 30
    assert device["periodic_samples"] >= 1
    assert report["windows_shared_gpu_memory"]["status"] == "unavailable"
    assert report["windows_shared_gpu_memory"]["devices"] == {}
    assert report["windows_shared_gpu_memory"]["last_error"] == "counter unavailable"


@pytest.mark.parametrize("url", ["http://localhost:8188", "http://127.0.0.2:8188", "http://[::1]:8188"])
def test_local_backends_are_eligible_for_host_sampling(url):
    assert verifier.is_local_backend(url)


def test_workflow_attaches_telemetry_for_local_backend_only(monkeypatch, capsys):
    telemetry = verifier.gpu_memory_telemetry
    calls = []

    def nvidia():
        calls.append("nvidia")
        return {"GPU-a": {"used_bytes": 0}}

    def shared():
        calls.append("shared")
        return {"adapter-a": {"used_bytes": 1}}

    def http(url, payload=None, **kwargs):
        endpoint = url.removeprefix("http://localhost:8188").removeprefix("http://example.test:8188")
        if endpoint == "/studio/laptop-memory/probe":
            return {"device": "cuda:0", "allocator_budget_bytes": 10}
        if endpoint == "/system_stats":
            return {"devices": []}
        if endpoint == "/prompt":
            if url.startswith("http://localhost:"):
                assert sorted(calls) == ["nvidia", "shared"]
            return {"prompt_id": "job"}
        if endpoint == "/history/job":
            return {"job": {"status": {"status_str": "success"}, "outputs": {"image": "result"}}}
        assert endpoint == "/studio/laptop-memory/job"
        return {"stages": [{"type": stage, "managed_gpu_weights_after_bytes": 0, "peak_reserved_bytes": 5}
                           for stage in ("CLIPTextEncode", "SamplerCustomAdvanced", "VAEDecode", "SaveImage")]}

    monkeypatch.setattr(telemetry, "nvidia_device_memory", nvidia)
    monkeypatch.setattr(telemetry, "windows_shared_gpu_memory", shared)
    monkeypatch.setattr(verifier.studio, "http_json", http)
    monkeypatch.setattr(verifier.studio, "build_flux2_fast_prompt", lambda *args: {})
    monkeypatch.setenv("STUDIO_GPU_PROFILE", "upstream")
    monkeypatch.setattr("sys.argv", ["verify_laptop_gpu.py", "--url", "http://localhost:8188"])

    assert verifier.main() == 0
    report = json.loads(capsys.readouterr().out.split("\n", 1)[1])
    assert report["stages"][0]["peak_reserved_bytes"] == 5
    local = report["independent_gpu_memory"]
    assert local["nvidia_device_memory"]["devices"]["GPU-a"]["observed_peak_bytes"] == 0
    assert local["windows_shared_gpu_memory"]["devices"]["adapter-a"]["observed_peak_bytes"] == 1

    sampled = calls.copy()
    monkeypatch.setattr("sys.argv", ["verify_laptop_gpu.py", "--url", "http://example.test:8188"])
    assert verifier.main() == 0
    assert calls == sampled
    remote = json.loads(capsys.readouterr().out.split("\n", 1)[1])["independent_gpu_memory"]
    assert remote["scope"] == "remote_backend"
    assert remote["nvidia_device_memory"]["status"] == "unavailable"
