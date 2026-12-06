"""Slice 38 tests for Qwen-Edit NVFP4, coalesced Stage A/B directional batching, SageAttention Dockerfile, and ext4 volume."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
from typing import Any

from aiohttp.test_utils import TestClient, TestServer
from PIL import Image, ImageDraw
import pytest

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from scripts import generate_directional_character, studio as studio_cli  # noqa: E402
from studio_mcp import server as mcp_server  # noqa: E402
from studio_runtime import (  # noqa: E402
    ai_inpaint,
    ai_outpaint_upscale,
    directional_character,
)
from studio_ui import server as ui_server  # noqa: E402


def _make_roots(tmp_path: Path) -> dict[str, Path]:
    roots = {
        "projects_root": tmp_path / "projects",
        "jobs_root": tmp_path / "studio_jobs",
        "chars_root": tmp_path / "characters",
        "worlds_root": tmp_path / "world_kits",
        "ui_kits_root": tmp_path / "ui_kits",
        "ui_layouts_root": tmp_path / "ui_layouts",
        "vfx_root": tmp_path / "vfx_kits",
        "dir_kits_root": tmp_path / "directional_characters",
        "mod_chars_root": tmp_path / "modular_characters",
        "rigs_root": tmp_path / "animation_rigs",
        "snapshots_root": tmp_path / "snapshots",
        "packs_root": tmp_path / "packs",
    }
    for p in roots.values():
        p.mkdir(parents=True, exist_ok=True)
    return roots


def _write_hero_png(path: Path, size: int = 128) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle((38, 20, 90, 110), fill=(68, 120, 180, 255), outline=(18, 16, 27, 255), width=2)
    d.ellipse((46, 8, 82, 38), fill=(230, 188, 150, 255), outline=(18, 16, 27, 255), width=2)
    im.save(path, "PNG")
    return path


def test_nvfp4_edit_loader_selection_and_gguf_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_models = tmp_path / "models"
    (fake_models / "diffusion_models").mkdir(parents=True, exist_ok=True)
    (fake_models / "unet").mkdir(parents=True, exist_ok=True)
    (fake_models / "unet" / "qwen-image-edit-2511-Q4_K_M.gguf").write_bytes(b"gguf")

    monkeypatch.setattr(studio_cli, "STUDIO_ROOT", tmp_path)
    monkeypatch.setattr(studio_cli, "gpu_supports_nvfp4", lambda: True)
    monkeypatch.setattr(studio_cli.gpu_caps, "gpu_supports_nvfp4", lambda: True)
    monkeypatch.setattr(ai_inpaint, "MODELS_DIR", fake_models)

    # 1. Absent NVFP4 file -> auto/nvfp4 falls back to GGUF cleanly
    assert studio_cli.edit_nvfp4_available() is False
    assert studio_cli.resolve_edit_quant_default() == "q4"
    assert studio_cli._build_edit_unet_loader_node("auto")["class_type"] == "UnetLoaderGGUF"
    assert studio_cli._build_edit_unet_loader_node("nvfp4")["class_type"] == "UnetLoaderGGUF"
    assert ai_inpaint.build_qwen_inpaint_graph("m.png", "mk.png", "pos", "neg")["1"]["class_type"] == "UnetLoaderGGUF"
    assert ai_outpaint_upscale.build_qwen_upscale_graph("m.png", "pos", "neg")["1"]["class_type"] == "UnetLoaderGGUF"
    assert ai_outpaint_upscale.inspect_upscale_capabilities(fake_models)["qwen_edit_model_present"] is True

    # 2. Present NVFP4 file -> auto/nvfp4 uses UNETLoader while explicit q4/q6 stays UnetLoaderGGUF
    (fake_models / "diffusion_models" / studio_cli.EDIT_NVFP4_UNET_FILE).write_bytes(b"nvfp4")
    assert studio_cli.edit_nvfp4_available() is True
    assert studio_cli.resolve_edit_quant_default() == "nvfp4"

    n_auto = studio_cli._build_edit_unet_loader_node("auto")
    assert n_auto["class_type"] == "UNETLoader"
    assert n_auto["inputs"]["unet_name"] == studio_cli.EDIT_NVFP4_UNET_FILE

    n_nv = studio_cli._build_edit_unet_loader_node("nvfp4")
    assert n_nv["class_type"] == "UNETLoader"

    n_q4 = studio_cli._build_edit_unet_loader_node("q4")
    n_q6 = studio_cli._build_edit_unet_loader_node("q6")
    assert n_q4["class_type"] == "UnetLoaderGGUF" and "Q4_K_M" in n_q4["inputs"]["unet_name"]
    assert n_q6["class_type"] == "UnetLoaderGGUF" and "Q6_K" in n_q6["inputs"]["unet_name"]

    g_edit = studio_cli.build_edit_2511_prompt(["hero.png"], "pos", "neg", 42, "nvfp4", 8, False, 512, 512, "p")
    assert g_edit["1"]["class_type"] == "UNETLoader"
    g_cond = studio_cli.build_edit_2511_from_cond_prompt("p.pt", "n.pt", ["hero.png"], 42, "nvfp4", 8, False, 512, 512, "p")
    assert g_cond["1"]["class_type"] == "UNETLoader"

    g_inp = ai_inpaint.build_qwen_inpaint_graph("m.png", "mk.png", "pos", "neg")
    assert g_inp["1"]["class_type"] == "UNETLoader"
    g_inp_q4 = ai_inpaint.build_qwen_inpaint_graph("m.png", "mk.png", "pos", "neg", quant="q4")
    assert g_inp_q4["1"]["class_type"] == "UnetLoaderGGUF"

    g_up = ai_outpaint_upscale.build_qwen_upscale_graph("m.png", "pos", "neg")
    assert g_up["1"]["class_type"] == "UNETLoader"
    g_up_cond = ai_outpaint_upscale.build_qwen_upscale_from_cond_graph("m.png", "p.pt", "n.pt")
    assert g_up_cond["1"]["class_type"] == "UNETLoader"


def test_directional_stage_only_split_a_then_b(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = _make_roots(tmp_path)
    monkeypatch.setattr(generate_directional_character, "STUDIO_ROOT", STUDIO_ROOT)
    monkeypatch.setattr(generate_directional_character, "JOBS_ROOT", r["jobs_root"])
    monkeypatch.setattr(generate_directional_character, "DIR_ROOT", r["dir_kits_root"])
    monkeypatch.setattr(generate_directional_character, "CHARS_ROOT", r["chars_root"])
    monkeypatch.setattr(generate_directional_character, "PROJECTS_ROOT", r["projects_root"])
    monkeypatch.setattr(generate_directional_character, "WORLDS_ROOT", r["worlds_root"])
    monkeypatch.setattr(generate_directional_character, "VFX_ROOT", r["vfx_root"])
    monkeypatch.setattr(generate_directional_character, "UI_KITS_ROOT", r["ui_kits_root"])
    monkeypatch.setattr(generate_directional_character.studio_cli, "free_comfy_memory", lambda *a, **k: None)

    hero_job = r["jobs_root"] / "20261124_080000_hero"
    _write_hero_png(hero_job / "hero.png")

    directional_character.create_directional_kit(
        r["dir_kits_root"],
        r["jobs_root"],
        r["chars_root"],
        name="Split Stage Knight",
        kit_id="split_knight",
        source_job_id="20261124_080000_hero",
        source_file="hero.png",
        direction_mode="4dir",
        actions=["idle", "walk"],
        anim_mode="gpu_wan",
        cell_size=128,
        pixel_crisp=True,
        generate_gpu=True,
    )

    batches_seen: list[str] = []

    def _fake_batch(args: list[str]) -> None:
        mpath = Path(args[0])
        mdata = json.loads(mpath.read_text(encoding="utf-8"))
        spath = Path(args[args.index("--summary-out") + 1])
        if "fusions" in mdata:
            batches_seen.append("fusions")
            recs = []
            for it in mdata["fusions"]:
                out_p = _write_hero_png(Path(it["out"]) / f"{it['name']}_clean.png")
                recs.append({"name": it["name"], "cutout_png": str(out_p), "raw_png": str(out_p)})
            spath.write_text(json.dumps({"ok": True, "fusions": recs}), encoding="utf-8")
            return
        if "animations" in mdata:
            batches_seen.append("animations")
            for it in mdata["animations"]:
                out_d = Path(it["out"])
                out_d.mkdir(parents=True, exist_ok=True)
                Image.new("RGBA", (512, 256), (90, 120, 160, 255)).save(out_d / f"{it['name']}_sheet.png", "PNG")
                (out_d / f"{it['name']}_animation.json").write_text(
                    json.dumps({"name": it["name"], "frameCount": 8, "fps": 12, "loop": True, "cellWidth": 128, "cellHeight": 128}),
                    encoding="utf-8",
                )
            spath.write_text(json.dumps({"ok": True, "animations": []}), encoding="utf-8")

    monkeypatch.setattr(generate_directional_character, "_run_studio_batch", _fake_batch)
    monkeypatch.setattr(
        generate_directional_character.directional_character,
        "run_directional_character_qa",
        lambda *_a, **_k: {"qa_score": 100, "qa_grade": "pass", "qa_flags": []},
    )

    # Pass A only -> creates directions & sets stage_a_ready, zero Wan animations run
    sum_a = tmp_path / "sum_a.json"
    kit_a = generate_directional_character.run_generation(
        "split_knight", anim_mode="gpu_wan", stage_only="a", job_id="20261124_080001_dir_split", summary_out=sum_a
    )
    assert len(batches_seen) >= 1 and set(batches_seen) == {"fusions"}
    assert kit_a["status"] == "stage_a_ready"
    assert all((r["dir_kits_root"] / "split_knight" / f"assets/directions/dir_{d}.png").is_file() for d in ("s", "e", "n", "w"))

    # Pass B only -> skips fusions, runs Wan animations cleanly, sets status='ready'
    batches_seen.clear()
    sum_b = tmp_path / "sum_b.json"
    kit_b = generate_directional_character.run_generation(
        "split_knight", anim_mode="gpu_wan", stage_only="b", job_id="20261124_080001_dir_split", summary_out=sum_b
    )
    assert batches_seen == ["animations"]
    assert kit_b["status"] == "ready"
    assert len(kit_b["clips"]) == 8


def test_coalescable_dir_batch_and_http_mcp_endpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Queue batch coalescing selector
    q = [
        {"job_id": "j_proc", "project_id": "p_dir", "kind": "directional_character", "status": "queued", "extra_args": ["c0", "--anim-mode", "fast_procedural"]},
        {"job_id": "j_wan1", "project_id": "p_dir", "kind": "directional_character", "status": "queued", "extra_args": ["c1", "--anim-mode", "gpu_wan"]},
        {"job_id": "j_reroll", "project_id": "p_dir", "kind": "directional_character", "status": "queued", "extra_args": ["c2", "--anim-mode", "gpu_wan", "--only-directions", "n"]},
        {"job_id": "j_wan2", "project_id": "p_dir", "kind": "directional_character", "status": "queued", "extra_args": ["c3", "--anim-mode", "gpu_wan"]},
        {"job_id": "j_wan3", "project_id": "p_dir", "kind": "directional_character", "status": "queued", "extra_args": ["c4", "--anim-mode", "gpu_wan"]},
    ]
    assert [x["job_id"] for x in ui_server._collect_coalescable_dir_batch(q, q[0])] == ["j_proc"]
    assert [x["job_id"] for x in ui_server._collect_coalescable_dir_batch(q, q[1])] == ["j_wan1", "j_wan2", "j_wan3"]
    assert [x["job_id"] for x in ui_server._collect_coalescable_dir_batch(q[:2], q[1])] == ["j_wan1"]

    # 2. MCP schema includes batch_directional_characters & HTTP endpoint creates + enqueues batch
    batch_tool = next((t for t in mcp_server.TOOLS if t["name"] == "batch_directional_characters"), None)
    assert batch_tool is not None

    r = _make_roots(tmp_path)
    hero_job = r["jobs_root"] / "20261124_080500_npc"
    _write_hero_png(hero_job / "npc_a.png")
    _write_hero_png(hero_job / "npc_b.png")

    monkeypatch.setattr(ui_server, "PROJECTS_ROOT", r["projects_root"])
    monkeypatch.setattr(ui_server, "JOBS_ROOT", r["jobs_root"])
    monkeypatch.setattr(ui_server, "CHARACTERS_ROOT", r["chars_root"])
    monkeypatch.setattr(ui_server, "DIRECTIONAL_KITS_ROOT", r["dir_kits_root"])
    monkeypatch.setattr(ui_server, "QUEUE_FILE", r["jobs_root"] / "_queue.json")
    monkeypatch.setattr(ui_server, "_check_birefnet_providers", lambda: [])
    monkeypatch.setattr(ui_server, "_check_models_status", lambda: {})

    state = ui_server.StudioState()
    enqueued: list[dict[str, Any]] = []

    async def _fake_enqueue(**kw):
        enqueued.append(kw)
        return {"queue_status": "queued", "queue_position": len(enqueued)}

    monkeypatch.setattr(state, "enqueue_batch_job", _fake_enqueue)
    app = ui_server.build_app(state)

    async def _run_http() -> None:
        async with TestClient(TestServer(app)) as client:
            resp = await client.post("/api/directional_characters/batch_generate", json={
                "animMode": "gpu_wan",
                "directionMode": "4dir",
                "actions": ["idle", "walk"],
                "pixelCrisp": True,
                "characters": [
                    {"name": "Guard A", "kitId": "guard_a", "sourceJobId": "20261124_080500_npc", "sourceFile": "npc_a.png"},
                    {"name": "Guard B", "kitId": "guard_b", "sourceJobId": "20261124_080500_npc", "sourceFile": "npc_b.png"},
                ],
            })
            assert resp.status == 200
            data = await resp.json()
            assert data["ok"] is True
            assert data["count"] == 2
            assert data["coalesced_stage_ab"] is True
            assert [k["id"] for k in data["directional_kits"]] == ["guard_a", "guard_b"]
            assert len(enqueued) == 2

    asyncio.run(_run_http())


def test_dockerfile_sageattention_and_compose_ext4_volume() -> None:
    dockerfile = (STUDIO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "SAGEATTN_REF=v2.2.0" in dockerfile
    assert "--use-sage-attention" not in dockerfile
    assert "--disable-fast-disk" in dockerfile
    assert "--cache-lru" in dockerfile

    compose = (STUDIO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "game-asset-studio:cu130-s38" in compose
    assert "game_asset_studio_models:/workspace/ComfyUI/models" in compose
    assert "game_asset_studio_models:/workspace/models" in compose
    assert (STUDIO_ROOT / "scripts" / "sync_models_to_volume.ps1").is_file()
