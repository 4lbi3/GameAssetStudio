"""Slice 57 suite: host/Docker anti-freeze guardrails + NanageddonSF4 dogfood fixes."""
from __future__ import annotations

import json
from pathlib import Path
import sys

from aiohttp.test_utils import TestClient, TestServer
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import studio as studio_cli  # noqa: E402
from studio_mcp import server as mcp_server  # noqa: E402
from studio_runtime import projects  # noqa: E402
from studio_ui import server as ui_server  # noqa: E402


def test_docker_compose_antifreeze_limits() -> None:
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert '"--reserve-vram", "4.0"' in compose
    assert 'cpus: "10"' in compose
    assert "mem_limit: 24g" in compose
    assert 'cpus: "4"' in compose
    assert "mem_limit: 6g" in compose


def test_studio_cli_async_cutout_default_and_flf2v_floor(tmp_path: Path) -> None:
    parser = studio_cli.build_parser()
    parsed = parser.parse_args(["batch", "manifest.json"])
    assert parsed.async_cutout is False

    p_start = tmp_path / "start.png"
    p_end = tmp_path / "end.png"
    Image.new("RGBA", (32, 32), (20, 80, 200, 255)).save(p_start, "PNG")
    Image.new("RGBA", (32, 32), (220, 80, 40, 255)).save(p_end, "PNG")

    segs = studio_cli.build_chained_flf2v_segments({
        "name": "short_attack",
        "prompt": "quick punch",
        "start_path": p_start,
        "end_path": p_end,
        "frames": 17,
        "seed": 123,
    })
    assert len(segs) == 2
    assert all(s["frames"] == 13 for s in segs)


@pytest.mark.asyncio
async def test_easy_cache_cell_size_512_serial_cutout_and_partial_style_guide(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jobs_root = tmp_path / "jobs"
    vfx_root = tmp_path / "vfx_kits"
    proj_root = tmp_path / "projects"
    chars_root = tmp_path / "characters"
    profs_root = tmp_path / "profiles"
    for d in (jobs_root, vfx_root, proj_root, chars_root, profs_root):
        d.mkdir(parents=True, exist_ok=True)

    (profs_root / "zero_cache_prof.json").write_text(
        json.dumps({
            "quant": "nvfp4",
            "noLightning": True,
            "steps": 20,
            "cfg": 3.5,
            "easyCache": 0.0,
            "width": 512,
            "height": 512,
            "cutout": "birefnet",
        }),
        encoding="utf-8",
    )

    src_job = "20261126_080000_hero_ref"
    src_dir = jobs_root / src_job
    src_dir.mkdir(parents=True)
    Image.new("RGBA", (64, 64), (200, 90, 40, 255)).save(src_dir / "hero_idle.png", "PNG")

    monkeypatch.setattr(ui_server, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(ui_server, "QUEUE_FILE", jobs_root / "_queue.json")
    monkeypatch.setattr(ui_server, "VFX_KITS_ROOT", vfx_root)
    monkeypatch.setattr(ui_server, "PROJECTS_ROOT", proj_root)
    monkeypatch.setattr(ui_server, "CHARACTERS_ROOT", chars_root)
    monkeypatch.setattr(ui_server, "PROFILES_DIR", profs_root)

    state = ui_server.StudioState()
    state.queue_paused = True
    app = ui_server.build_app(state)

    async with TestClient(TestServer(app)) as client:
        # 1. Stills honors profile easyCache=0.0 AND passes --no-async-cutout
        r_stills = await client.post(
            "/api/run/stills",
            json={
                "profile": "zero_cache_prof.json",
                "tier": "pbr20",
                "promptsText": "nan_pose: dynamic uppercut strike",
            },
        )
        assert r_stills.status == 200
        d_stills = await r_stills.json()
        m_stills = json.loads((jobs_root / d_stills["job_id"] / "manifest.json").read_text(encoding="utf-8"))
        assert m_stills["defaults"]["easyCache"] == 0.0
        q_stills = next(it for it in state.queue_items if it["job_id"] == d_stills["job_id"])
        assert "--no-async-cutout" in q_stills["extra_args"]

        # 2. Stills request easy_cache override wins over profile default
        r_stills_ov = await client.post(
            "/api/run/stills",
            json={
                "profile": "zero_cache_prof.json",
                "tier": "pbr20",
                "easy_cache": 0.25,
                "promptsText": "nan_pose2: dynamic guard pose",
            },
        )
        assert r_stills_ov.status == 200
        d_ov = await r_stills_ov.json()
        m_ov = json.loads((jobs_root / d_ov["job_id"] / "manifest.json").read_text(encoding="utf-8"))
        assert m_ov["defaults"]["easyCache"] == 0.25

        # 3. Animate accepts cellSize=512, easyCache=0.0, and queues --no-async-cutout
        r_anim = await client.post(
            "/api/run/animate",
            json={
                "sourceJobId": src_job,
                "sourceFile": "hero_idle.png",
                "preset": "attack",
                "qualityTier": "pixel_high",
                "cellSize": 512,
                "easy_cache": 0.0,
            },
        )
        assert r_anim.status == 200
        d_anim = await r_anim.json()
        m_anim = json.loads((jobs_root / d_anim["job_id"] / "manifest.json").read_text(encoding="utf-8"))
        assert m_anim["animations"][0]["cellSize"] == 512
        assert m_anim["animations"][0]["easyCache"] == 0.0
        q_anim = next(it for it in state.queue_items if it["job_id"] == d_anim["job_id"])
        assert "--no-async-cutout" in q_anim["extra_args"]
        assert "--async-cutout" not in q_anim["extra_args"]

        # 4. Batch animate accepts cellSize=512, easyCache=0.0, and queues --no-async-cutout
        r_batch = await client.post(
            "/api/run/animate/batch",
            json={
                "cellSize": 512,
                "qualityTier": "pixel_high",
                "easyCache": 0.0,
                "items": [{"sourceJobId": src_job, "sourceFile": "hero_idle.png", "preset": "idle"}],
            },
        )
        assert r_batch.status == 200
        d_batch = await r_batch.json()
        m_batch = json.loads((jobs_root / d_batch["job_id"] / "manifest.json").read_text(encoding="utf-8"))
        assert m_batch["animations"][0]["cellSize"] == 512
        assert m_batch["animations"][0]["easyCache"] == 0.0
        q_batch = next(it for it in state.queue_items if it["job_id"] == d_batch["job_id"])
        assert "--no-async-cutout" in q_batch["extra_args"]

        # 5. Partial style_guide update preserves omitted fields and sibling subject_rules
        proj = projects.create_project(
            proj_root,
            name="SF4 Test",
            project_id="sf4_merge",
            style_guide={
                "art_direction": "HD painterly ink fighters",
                "line_style": "crisp_dark_ink",
                "shading_style": "painted",
                "style_strength": "strict",
                "outline_px": 2,
                "subject_rules": {
                    "human": "expressive sumi-e ink likeness",
                    "creature": "towering demon aura",
                },
            },
        )
        assert proj["style_guide"]["line_style"] == "crisp_dark_ink"
        r_put = await client.put(
            "/api/projects/sf4_merge/style_guide",
            json={
                "styleGuide": {
                    "negative_guardrails": "pixel art, glasses, blurry",
                    "subject_rules": {"human": "updated human directive"},
                }
            },
        )
        assert r_put.status == 200
        d_put = await r_put.json()
        sg = d_put["style_guide"]
        assert sg["line_style"] == "crisp_dark_ink"
        assert sg["shading_style"] == "painted"
        assert sg["style_strength"] == "strict"
        assert sg["outline_px"] == 2
        assert sg["art_direction"] == "HD painterly ink fighters"
        assert sg["negative_guardrails"] == "pixel art, glasses, blurry"
        assert sg["subject_rules"]["human"] == "updated human directive"
        assert sg["subject_rules"]["creature"] == "towering demon aura"


def test_mcp_schemas_expose_512_cell_size_and_easy_cache() -> None:
    tools = {t["name"]: t for t in mcp_server.TOOLS}
    assert len(tools) == 126
    assert "easy_cache" in tools["generate_stills"]["inputSchema"]["properties"]
    anim_props = tools["animate_sprite"]["inputSchema"]["properties"]
    assert anim_props["cell_size"]["maximum"] == 512
    assert "easy_cache" in anim_props
    batch_props = tools["batch_animate_sprites"]["inputSchema"]["properties"]
    assert batch_props["cell_size"]["maximum"] == 512
    assert "easy_cache" in batch_props
    assert "easy_cache" in batch_props["items"]["items"]["properties"]
