"""Slice 47 regression suite: Security (CSWSH/DNS-rebinding/XSS/pickle), locks, streaming snapshots, MCP, batch seeds & reroll parity."""
from __future__ import annotations

import http.client
import importlib.util
import json
from pathlib import Path
import re
import sys
import types
from typing import Any
import zipfile

from aiohttp.test_utils import TestClient, TestServer
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import studio as studio_cli  # noqa: E402
from studio_mcp import server as mcp_server  # noqa: E402
from studio_runtime import project_snapshots, projects, resource_locks  # noqa: E402
from studio_ui import server as ui_server  # noqa: E402


def _make_roots(tmp_path: Path) -> dict[str, Path]:
    roots = {
        "projects_root": tmp_path / "projects",
        "jobs_root": tmp_path / "jobs",
        "chars_root": tmp_path / "characters",
        "dir_kits_root": tmp_path / "dir_kits",
        "ui_kits_root": tmp_path / "ui_kits",
        "worlds_root": tmp_path / "world_kits",
        "vfx_root": tmp_path / "vfx_kits",
        "scenes_root": tmp_path / "scenes",
        "mod_chars_root": tmp_path / "modular_chars",
        "ui_layouts_root": tmp_path / "ui_layouts",
        "snapshots_root": tmp_path / "snapshots",
    }
    for p in roots.values():
        p.mkdir(parents=True, exist_ok=True)
    return roots


def test_dual_module_lock_unification_and_unique_tmp_paths(tmp_path: Path) -> None:
    assert ui_server.resource_locks is resource_locks
    assert ui_server.projects is projects
    assert projects._get_project_lock("alpha") is resource_locks.get_resource_lock("project:alpha")

    p = tmp_path / "sample.json"
    t1 = resource_locks.unique_tmp_path(p, ".tmp")
    t2 = resource_locks.unique_tmp_path(p, ".tmp")
    assert t1 != t2 and t1.parent == p.parent and t1.name.endswith(".tmp")

    # No remaining fixed `.with_suffix(...".tmp")` patterns in studio_runtime/
    fixed_hits: list[str] = []
    for py_file in (ROOT / "studio_runtime").glob("*.py"):
        if py_file.name == "resource_locks.py":
            continue
        txt = py_file.read_text(encoding="utf-8")
        if re.search(r'\.with_suffix\([^)]*\.tmp', txt) or re.search(r'\.with_name\([^)]*\+\s*"\.tmp"', txt):
            fixed_hits.append(py_file.name)
    assert fixed_hits == [], f"Fixed .tmp writers still present: {fixed_hits}"


@pytest.mark.asyncio
async def test_ws_cswsh_dns_rebinding_security_headers_and_asset_ext_allowlist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = _make_roots(tmp_path)
    monkeypatch.setattr(ui_server, "JOBS_ROOT", r["jobs_root"])
    monkeypatch.setattr(ui_server, "PROJECTS_ROOT", r["projects_root"])

    jdir = r["jobs_root"] / "20261125_000001_sec_test"
    jdir.mkdir(parents=True, exist_ok=True)
    Image.new("RGBA", (16, 16), (40, 120, 200, 255)).save(jdir / "hero.png", "PNG")
    (jdir / "manifest.json").write_text('{"secret": true}', encoding="utf-8")
    (jdir / "worker.log").write_text("internal log", encoding="utf-8")

    state = ui_server.StudioState()
    app = ui_server.build_app(state)
    async with TestClient(TestServer(app)) as client:
        # 1. CSWSH blocked on GET /ws for cross-origin and cross-site
        ws_evil = await client.get("/ws", headers={"Origin": "https://evil.example"})
        assert ws_evil.status == 403
        ws_xsite = await client.get("/ws", headers={"Sec-Fetch-Site": "cross-site"})
        assert ws_xsite.status == 403

        # 2. DNS-rebinding attack (Host matches evil Origin) is blocked
        rebind = await client.post(
            "/api/projects",
            json={"name": "Rebind Test"},
            headers={"Host": "attacker.rebind:8190", "Origin": "http://attacker.rebind:8190"},
        )
        assert rebind.status == 403

        # 3. Legitimate localhost Origin passes and receives security headers
        ok_resp = await client.post(
            "/api/projects",
            json={"name": "Safe Local Project"},
            headers={"Origin": "http://127.0.0.1:8190"},
        )
        assert ok_resp.status == 200
        assert ok_resp.headers.get("X-Content-Type-Options") == "nosniff"
        assert ok_resp.headers.get("X-Frame-Options") == "DENY"
        assert ok_resp.headers.get("Referrer-Policy") == "no-referrer"

        # 4. /assets/{job_id}/{filename} serves images but blocks manifest.json, worker.log & internal _ dirs
        img_resp = await client.get("/assets/20261125_000001_sec_test/hero.png")
        assert img_resp.status == 200
        man_resp = await client.get("/assets/20261125_000001_sec_test/manifest.json")
        assert man_resp.status == 403
        log_resp = await client.get("/assets/20261125_000001_sec_test/worker.log")
        assert log_resp.status == 403
        priv_resp = await client.get("/assets/_internal/foo.png")
        assert priv_resp.status == 403


def test_safe_conditioning_serialization_weights_only_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    import numpy as np

    # Load studio_batch_nodes with a stub folder_paths module pointing at tmp_path
    stub_fp = types.ModuleType("folder_paths")
    stub_fp.get_output_directory = lambda: str(tmp_path)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "folder_paths", stub_fp)

    # Stub comfy.clip_vision.Output to test round-trip fidelity under weights_only=True
    stub_comfy = types.ModuleType("comfy")
    stub_cv = types.ModuleType("comfy.clip_vision")

    class _FakeOutput:
        def __getitem__(self, key: str) -> Any:
            return getattr(self, key)

        def __setitem__(self, key: str, item: Any) -> None:
            setattr(self, key, item)

    _FakeOutput.__module__ = "comfy.clip_vision"
    _FakeOutput.__name__ = "Output"
    stub_cv.Output = _FakeOutput  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "comfy", stub_comfy)
    monkeypatch.setitem(sys.modules, "comfy.clip_vision", stub_cv)

    node_file = ROOT / "custom_nodes" / "studio_batch_nodes" / "__init__.py"
    src = node_file.read_text(encoding="utf-8")
    assert "weights_only=True" in src and "weights_only=False" not in src

    spec = importlib.util.spec_from_file_location("studio_batch_nodes_s47_test", node_file)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cv_out = _FakeOutput()
    cv_out["last_hidden_state"] = torch.ones((1, 4, 8), dtype=torch.float32)
    cond = [[torch.randn((1, 6, 16)), {"pooled_output": torch.zeros((1, 16)), "scale": np.float32(1.5), "clip_vision_output": cv_out}]]

    saver = mod.StudioSaveConditioning()
    saver.save(cond, "_cond_cache/test_cond.pt")
    loader = mod.StudioLoadConditioningBatch()
    (loaded,) = loader.load_batch("_cond_cache/test_cond.pt")
    assert torch.allclose(loaded[0][0], cond[0][0])
    assert loaded[0][1]["scale"] == pytest.approx(1.5)
    assert isinstance(loaded[0][1]["clip_vision_output"], _FakeOutput)
    assert torch.allclose(loaded[0][1]["clip_vision_output"]["last_hidden_state"], cv_out["last_hidden_state"])

    # Arbitrary custom classes outside allowlist must be rejected on save
    class _ArbitraryExploit:
        pass

    with pytest.raises(TypeError, match="Unsupported conditioning metadata type"):
        saver.save([[torch.zeros((1, 2)), {"bad": _ArbitraryExploit()}]], "_cond_cache/bad.pt")


def test_snapshot_streaming_restore_preserves_include_assets_backup_and_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = _make_roots(tmp_path)
    jdir = r["jobs_root"] / "job_asset_1"
    jdir.mkdir(parents=True, exist_ok=True)
    (jdir / "manifest.json").write_text(json.dumps({"stills": [{"name": "hero"}]}), encoding="utf-8")
    asset_png = jdir / "hero_rgba.png"
    Image.new("RGBA", (32, 32), (10, 200, 90, 255)).save(asset_png, "PNG")
    orig_bytes = asset_png.read_bytes()

    proj = projects.create_project(r["projects_root"], name="Snap Streaming", linked_jobs=["job_asset_1"])
    snap = project_snapshots.create_project_snapshot(
        r, r["snapshots_root"], proj["id"], label="with_assets", include_assets=True
    )
    sid = snap["snapshot"]["snapshot_id"]

    # Mutate binary asset after snapshot
    Image.new("RGBA", (32, 32), (240, 20, 20, 255)).save(asset_png, "PNG")
    mutated_bytes = asset_png.read_bytes()
    assert mutated_bytes != orig_bytes

    # Restore must restore original PNG AND preserve mutated PNG in pre_restore backup with include_assets=True
    res = project_snapshots.restore_project_snapshot(r, r["snapshots_root"], proj["id"], sid)
    assert res["ok"] is True
    assert res["pre_restore_include_assets"] is True
    assert asset_png.read_bytes() == orig_bytes

    pre_id = res["pre_restore_snapshot_id"]
    assert pre_id
    pre_manifest = json.loads((r["snapshots_root"] / proj["id"] / pre_id / "snapshot_manifest.json").read_text(encoding="utf-8"))
    assert pre_manifest["include_assets"] is True
    with zipfile.ZipFile(r["snapshots_root"] / proj["id"] / pre_id / "backup.zip", "r") as zf:
        assert zf.read("studio_jobs/job_asset_1/hero_rgba.png") == mutated_bytes

    # Anti-zip-bomb uncompressed byte cap triggers before altering disk
    monkeypatch.setattr(project_snapshots, "MAX_SNAPSHOT_UNCOMPRESSED_BYTES", 32)
    with pytest.raises(ValueError, match="maximum uncompressed safety limit"):
        project_snapshots.restore_project_snapshot(r, r["snapshots_root"], proj["id"], sid)


def test_mcp_http_retries_only_idempotent_methods_and_quotes_slashes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = {"GET": 0, "POST": 0}

    class _FakeResp:
        status = 200
        reason = "OK"

        def read(self) -> bytes:
            return b'{"ok": true}'

    class _FakeConn:
        def request(self, method: str, path: str, body: Any = None, headers: Any = None) -> None:
            attempts[method] = attempts.get(method, 0) + 1
            if attempts[method] == 1:
                raise http.client.RemoteDisconnected("peer closed")

        def getresponse(self) -> _FakeResp:
            return _FakeResp()

        def close(self) -> None:
            pass

    monkeypatch.setattr(mcp_server, "_get_keepalive_conn", lambda _url: (_FakeConn(), ""))
    monkeypatch.setattr(mcp_server, "_reset_keepalive_conn", lambda: None)

    # Idempotent GET retries once and succeeds
    assert mcp_server._http_json("/api/state", method="GET") == {"ok": True}
    assert attempts["GET"] == 2

    # Non-idempotent POST must NEVER silently retry on connection drop
    with pytest.raises(RuntimeError, match="unreachable"):
        mcp_server._http_json("/api/run/stills", method="POST", body={"promptsText": "slime"})
    assert attempts["POST"] == 1

    # Every quote() call in studio_mcp/server.py passes safe=""
    import ast  # noqa: PLC0415

    tree = ast.parse((ROOT / "studio_mcp" / "server.py").read_text(encoding="utf-8"))
    quote_calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "quote"
    ]
    assert len(quote_calls) >= 40
    for call in quote_calls:
        safe_kw = next((kw for kw in call.keywords if kw.arg == "safe"), None)
        assert safe_kw is not None and isinstance(safe_kw.value, ast.Constant) and safe_kw.value.value == "", (
            f"Unprotected quote() at line {call.lineno}"
        )


@pytest.mark.asyncio
async def test_micro_batch_seed_aliasing_and_promote_pbr_batch_slot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Graph builders inject LatentFromBatch when batch_slot > 0 (and keep plain EmptySD3LatentImage when batch_slot == 0)
    g0 = studio_cli.build_concept_prompt("knight", "blurry", 500, 20, 768, 768, "k0", batch_slot=0)
    assert "12b" not in g0 and g0["20"]["inputs"]["latent_image"] == ["12", 0]

    g2 = studio_cli.build_concept_prompt("knight", "blurry", 500, 20, 768, 768, "k2", batch_slot=2)
    assert g2["12"]["inputs"]["batch_size"] == 3
    assert g2["12b"]["class_type"] == "LatentFromBatch"
    assert g2["12b"]["inputs"]["batch_index"] == 2 and g2["12b"]["inputs"]["length"] == 1
    assert g2["20"]["inputs"]["latent_image"] == ["12b", 0]

    gc3 = studio_cli.build_concept_from_cond_prompt(
        ["pos.pt"], ["neg.pt"], 500, 20, 768, 768, "kc3", batch_size=1, batch_slot=3
    )
    assert gc3["12"]["inputs"]["batch_size"] == 4
    assert gc3["12b"]["class_type"] == "LatentFromBatch" and gc3["12b"]["inputs"]["batch_index"] == 3
    assert gc3["20"]["inputs"]["latent_image"] == ["12b", 0]

    # 2. api_run_rerun(mode="promote_pbr") preserves batch_seed + batch_slot and forces batch_size=1
    r = _make_roots(tmp_path)
    monkeypatch.setattr(ui_server, "JOBS_ROOT", r["jobs_root"])
    monkeypatch.setattr(ui_server, "PROJECTS_ROOT", r["projects_root"])
    src_jid = "20261125_000002_micro_batch"
    src_dir = r["jobs_root"] / src_jid
    src_dir.mkdir(parents=True, exist_ok=True)
    (src_dir / "manifest.json").write_text(
        json.dumps({
            "defaults": {"mode": "concept", "quant": "nvfp4", "steps": 8, "cfg": 1.0},
            "stills": [
                {"name": "hero_a", "prompt": "a", "seed": 1000},
                {"name": "hero_b", "prompt": "b", "seed": 1101},
            ],
        }),
        encoding="utf-8",
    )
    (src_dir / "batch_summary.json").write_text(
        json.dumps({
            "stills": [
                {"name": "hero_a", "seed": 1000, "batch_seed": 1000, "batch_slot": 0, "batch_size": 2},
                {"name": "hero_b", "seed": 1101, "batch_seed": 1000, "batch_slot": 1, "batch_size": 2},
            ]
        }),
        encoding="utf-8",
    )

    state = ui_server.StudioState()
    captured: list[dict[str, Any]] = []

    async def _fake_enqueue(**kwargs: Any) -> dict[str, Any]:
        captured.append(kwargs)
        return {"queued": True, "position": 1}

    monkeypatch.setattr(state, "enqueue_batch_job", _fake_enqueue)
    app = ui_server.build_app(state)
    async with TestClient(TestServer(app)) as client:
        resp = await client.post(
            "/api/run/rerun",
            json={"sourceJobId": src_jid, "mode": "promote_pbr", "names": ["hero_b"]},
        )
        assert resp.status == 200
        body = await resp.json()
        new_man = json.loads((r["jobs_root"] / body["job_id"] / "manifest.json").read_text(encoding="utf-8"))
        promoted = new_man["stills"][0]
        assert promoted["seed"] == 1000
        assert promoted["batchSlot"] == 1
        assert captured and captured[0]["extra_args"][:2] == ["--batch-size", "1"]


def test_directional_reroll_preserves_lora_palette_and_avoids_double_outline() -> None:
    src = (ROOT / "scripts" / "generate_directional_character.py").read_text(encoding="utf-8")
    assert 'manifest_a["defaults"]["outlineOps"]' not in src
    assert 'manifest_rr["defaults"]["paletteLockOps"]' in src
    assert 'manifest_rr["defaults"]["styleLora"]' in src
    assert "refinement._apply_outline_rgba(" in src


def test_frontend_xss_escaping_delete_confirm_ws_offline_and_draft_guards() -> None:
    html = (ROOT / "studio_ui" / "index.html").read_text(encoding="utf-8")
    core = (ROOT / "studio_ui" / "static" / "js" / "app_core.js").read_text(encoding="utf-8")
    studios = (ROOT / "studio_ui" / "static" / "js" / "app_studios.js").read_text(encoding="utf-8")
    pro = (ROOT / "studio_ui" / "static" / "js" / "app_pro_editors.js").read_text(encoding="utf-8")

    # Single quote escaped in esc() and dopesheet event title escaped
    assert ".replace(/'/g, \"&#39;\")" in core
    assert "(${esc(ev)})" in pro
    assert "(${ev})" not in pro

    # Offline banner, WS exponential backoff, dirty-draft beforeunload & delete confirmations
    assert 'id="wsOfflineBanner"' in html
    assert "function confirmDestructive(" in core
    assert "function hasUnsavedStudioDrafts()" in core
    assert 'window.addEventListener("beforeunload"' in core
    assert core.count("confirmDestructive(") >= 7  # definition + 6 DELETE handlers
    assert studios.count("confirmDestructive(") >= 2  # scDeleteBtn + uilDeleteBtn
    assert "_setWsOfflineUi(true" in core and "Math.pow(1.7" in core
    assert "window._isModProDraftDirty" in pro
    assert 'window.addEventListener("blur"' in pro

    # CSS variable typo fixed
    assert "var(--panel2)" not in core and "var(--panel2)" not in studios
