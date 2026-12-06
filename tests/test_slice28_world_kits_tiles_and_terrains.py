from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import generate_world_kit
from studio_runtime import export_validator, world_kit, world_kit_exporters


def _laplacian_variance(arr_rgb: np.ndarray) -> float:
    gray = (
        0.299 * arr_rgb[:, :, 0].astype(np.float64)
        + 0.587 * arr_rgb[:, :, 1].astype(np.float64)
        + 0.114 * arr_rgb[:, :, 2].astype(np.float64)
    )
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(np.var(lap))


def _make_textured_source(w: int = 256, h: int = 256) -> Image.Image:
    y, x = np.mgrid[0:h, 0:w]
    # Non-periodic gradient across borders + crisp high-frequency checkerboard & ridges inside.
    r = np.clip(40 + (x * 180) // max(1, w - 1) + ((x // 4 + y // 4) % 2) * 35, 0, 255)
    g = np.clip(50 + (y * 170) // max(1, h - 1) + ((x // 3) % 2) * 30, 0, 255)
    b = np.clip(90 + (((x * 7 + y * 5) // 8) % 2) * 45 - (x * 40) // max(1, w - 1), 0, 255)
    rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def test_make_seamless_tile_dp_quilting_sharp_and_periodic() -> None:
    src = _make_textured_source(256, 256)
    src_resized = src.resize((128, 128), Image.Resampling.LANCZOS)
    raw_arr = np.asarray(src_resized, dtype=np.float32)
    raw_h_seam = float(np.mean(np.abs(raw_arr[:, 0] - raw_arr[:, -1])))
    raw_v_seam = float(np.mean(np.abs(raw_arr[0, :] - raw_arr[-1, :])))

    out = world_kit.make_seamless_tile(src, 128, pixel_crisp=False)
    assert out.size == (128, 128)
    arr = np.asarray(out.convert("RGB"), dtype=np.float32)

    out_h_seam = float(np.mean(np.abs(arr[:, 0] - arr[:, -1])))
    out_v_seam = float(np.mean(np.abs(arr[0, :] - arr[-1, :])))
    assert out_h_seam < raw_h_seam * 0.45
    assert out_v_seam < raw_v_seam * 0.45

    center_var = _laplacian_variance(arr[32:96, 32:96])
    edge_var = _laplacian_variance(arr[:24, :])
    assert center_var > 80.0
    assert center_var >= edge_var * 0.35

    raw_crisp = np.asarray(src.resize((64, 64), Image.Resampling.NEAREST), dtype=np.float32)
    raw_crisp_h_seam = float(np.mean(np.abs(raw_crisp[:, 0] - raw_crisp[:, -1])))
    crisp = world_kit.make_seamless_tile(src, 64, pixel_crisp=True)
    assert crisp.size == (64, 64)
    crisp_arr = np.asarray(crisp.convert("RGB"), dtype=np.float32)
    out_crisp_h_seam = float(np.mean(np.abs(crisp_arr[:, 0] - crisp_arr[:, -1])))
    assert out_crisp_h_seam < raw_crisp_h_seam * 0.45


def test_make_horizontal_seamless_backdrop_wrap_and_sharpness() -> None:
    src = _make_textured_source(512, 256)
    src_arr = np.asarray(src.resize((256, 128), Image.Resampling.LANCZOS), dtype=np.float32)
    raw_h_seam = float(np.mean(np.abs(src_arr[:, 0] - src_arr[:, -1])))

    bd = world_kit.make_horizontal_seamless_backdrop(src, width=256, height=128, pixel_crisp=False)
    assert bd.size == (256, 128)
    arr = np.asarray(bd.convert("RGB"), dtype=np.float32)
    out_h_seam = float(np.mean(np.abs(arr[:, 0] - arr[:, -1])))
    assert out_h_seam < raw_h_seam * 0.45
    assert _laplacian_variance(arr[24:104, 64:192]) > 80.0


def test_blob_autotile_edge_periodic_wobble_and_side_scroller_no_haze() -> None:
    # Edge-periodic wobble is keyed by side_id + seed, independent of which neighbor bitmask is requested.
    wob_top = world_kit._edge_periodic_wobble(64, 0, False, 77)
    wob_top_again = world_kit._edge_periodic_wobble(64, 0, False, 77)
    np.testing.assert_allclose(wob_top, wob_top_again)
    assert abs(float(wob_top[0])) < 0.35 and abs(float(wob_top[-1])) < 0.35

    # Two 8-neighbor masks sharing open North edge (BLOB_N=0, BLOB_W=0, BLOB_E=0) while toggling South neighbor (BLOB_S=16).
    m_isolated, _, _ = world_kit._blob_autotile_mask(64, 0, pixel_crisp=False, seed=77, edge_ratio=0.19)
    m_south_conn, _, _ = world_kit._blob_autotile_mask(64, world_kit.BLOB_S, pixel_crisp=False, seed=77, edge_ratio=0.19)
    assert m_isolated.shape == (64, 64)
    # Top open edge center columns use identical North wobble & contour.
    np.testing.assert_allclose(m_isolated[:20, 22:42], m_south_conn[:20, 22:42], atol=1e-6)

    # Side-scroller blob atlas must have zero RGB on alpha==0 pixels (no grey halo) and controlled edge haze.
    primary = Image.new("RGB", (64, 64), (210, 40, 30))
    secondary = Image.new("RGB", (64, 64), (30, 80, 200))
    side_atlas = world_kit.build_blob_autotile_atlas(
        primary, secondary, 64, perspective="side_scroller", pixel_crisp=False, seed=42
    )
    arr = np.asarray(side_atlas, dtype=np.uint8)
    assert arr.shape == (6 * 64, 8 * 64, 4)
    transparent = arr[:, :, 3] == 0
    assert int(np.sum(transparent)) > 0
    assert int(np.max(arr[transparent, :3])) == 0
    non_opaque = arr[:, :, 3] < 240
    haze_frac = float(np.sum((arr[:, :, 3] > 16) & (arr[:, :, 3] < 180))) / float(np.sum(non_opaque))
    assert haze_frac <= 0.14

    # Top-down height-modulated blend stays bounded in RGBA.
    td_atlas = world_kit.build_blob_autotile_atlas(
        _make_textured_source(64, 64), secondary, 64, perspective="top_down", pixel_crisp=False, seed=42
    )
    td_arr = np.asarray(td_atlas, dtype=np.uint8)
    assert td_arr.shape == (6 * 64, 8 * 64, 4)
    assert int(np.min(td_arr[:, :, 3])) == 255


def test_isometric_tile_atlas_45deg_rotation_and_bevel() -> None:
    # Horizontal stripes in source (varies along Y only, constant along X).
    h, w = 128, 128
    y = np.arange(h)[:, None]
    stripe_val = np.where((y // 8) % 2 == 0, 230, 40).astype(np.uint8)
    stripe_rgb = np.repeat(np.repeat(stripe_val, w, axis=1)[:, :, None], 3, axis=2)
    primary = Image.fromarray(stripe_rgb, mode="RGB")
    secondary = Image.new("RGB", (128, 128), (30, 40, 60))

    iso = world_kit.build_isometric_tile_atlas(primary, secondary, 128, pixel_crisp=False, seed=11)
    # Isometric atlas is 4x4 grid of (iso_w=ts, iso_h=ts//2).
    assert iso.size == (4 * 128, 4 * 64)
    arr = np.asarray(iso, dtype=np.uint8)
    # Full mask == 15 sits at col=3, row=3.
    tile15 = arr[3 * 64 : 4 * 64, 3 * 128 : 4 * 128]
    # Corners of (128, 64) bounding box outside diamond must be transparent; center is opaque.
    assert int(tile15[1, 1, 3]) == 0
    assert int(tile15[1, 126, 3]) == 0
    assert int(tile15[62, 1, 3]) == 0
    assert int(tile15[32, 64, 3]) == 255

    # Horizontal stripes rotated 45 deg vary strongly along the horizontal midline inside the diamond.
    mid_row_luma = tile15[32, 24:104, 0].astype(np.float32)
    assert float(np.std(mid_row_luma)) > 30.0

    # Uniform primary verifies seamless interior mask==15 (no grid darkening) & directional bevel shading on transition mask==9.
    flat = Image.new("RGB", (128, 128), (160, 160, 160))
    iso_flat = np.asarray(
        world_kit.build_isometric_tile_atlas(flat, flat, 128, pixel_crisp=False, seed=11),
        dtype=np.uint8,
    )
    t15 = iso_flat[3 * 64 : 4 * 64, 3 * 128 : 4 * 128]
    # Sample bottom-left bevel rim vs bottom-right bevel rim inside diamond (diamond_d in (0.89, 0.96), ny > 0.1).
    yy, xx = np.mgrid[0:64, 0:128].astype(np.float32)
    nx = (xx - 63.5) / 64.0
    ny = (yy - 31.5) / 32.0
    dd = np.abs(nx) + np.abs(ny)
    t15_left = t15[(dd > 0.89) & (dd < 0.96) & (ny > 0.1) & (nx < -0.1), 0]
    assert abs(float(np.mean(t15_left)) - 160.0) < 2.0
    # Mask == 9 (col=1, row=2): exposed lower borders apply left < right directional bevel shading.
    t9 = iso_flat[2 * 64 : 3 * 64, 1 * 128 : 2 * 128]
    left_rim = t9[(dd > 0.89) & (dd < 0.96) & (ny > 0.1) & (nx < -0.1), 0]
    right_rim = t9[(dd > 0.89) & (dd < 0.96) & (ny > 0.1) & (nx > 0.1), 0]
    assert left_rim.size > 5 and right_rim.size > 5
    assert float(np.mean(left_rim)) < float(np.mean(right_rim))


def test_world_kit_qa_detects_center_blur_and_edge_haze(tmp_path: Path) -> None:
    kit_dir = tmp_path / "qa_kit"
    (kit_dir / "tiles").mkdir(parents=True)

    # Tile with crisp outer frame/corners but heavily blurred center -> triggers "tile_center_blur" (-20).
    src = _make_textured_source(128, 128)
    blurred = src.filter(ImageFilter.GaussianBlur(radius=4.5))
    arr_sharp = np.asarray(src, dtype=np.uint8).copy()
    arr_blur = np.asarray(blurred, dtype=np.uint8)
    arr_sharp[32:96, 32:96] = arr_blur[32:96, 32:96]
    tile_path = kit_dir / "tiles" / "tile_primary.png"
    Image.fromarray(arr_sharp, mode="RGB").save(tile_path)

    # Side-scroller blob atlas with heavy semi-transparent fringe -> triggers "atlas_edge_haze".
    haze_atlas = np.zeros((64 * 6, 64 * 8, 4), dtype=np.uint8)
    haze_atlas[:, :, :3] = 140
    haze_atlas[:, :, 3] = 128
    atlas_path = kit_dir / "tiles" / "atlas_47_blob.png"
    Image.fromarray(haze_atlas, mode="RGBA").save(atlas_path)

    kit = {
        "id": "qa_kit",
        "perspective": "side_scroller",
        "tile_size": 128,
        "pixel_crisp": False,
        "blob_atlas_file": "tiles/atlas_47_blob.png",
        "components": [
            {"id": "tile_primary", "kind": "tile", "label": "Primary", "file": "tiles/tile_primary.png"},
            {"id": "atlas_blob", "kind": "atlas", "label": "47-Blob", "file": "tiles/atlas_47_blob.png"},
        ],
    }
    qa = world_kit.run_world_kit_qa(kit_dir, kit)
    by_id = {c["id"]: c for c in qa["components"]}
    assert "tile_center_blur" in by_id["tile_primary"]["qa_flags"]
    assert by_id["tile_primary"]["qa_score"] <= 80
    assert "atlas_edge_haze" in by_id["atlas_blob"]["qa_flags"]
    assert by_id["atlas_blob"]["qa_score"] <= 85


def test_prop_scale_classes_and_grounding(tmp_path: Path) -> None:
    assert generate_world_kit._infer_prop_scale_class({"id": "small_mushroom", "name": "Small Glow Mushroom"}) == "small"
    assert generate_world_kit._infer_prop_scale_class({"id": "oak_tree", "name": "Large Ancient Oak Tree"}) == "large"
    assert generate_world_kit._infer_prop_scale_class({"id": "stone_obelisk", "name": "Runic Obelisk"}) == "large"
    assert generate_world_kit._infer_prop_scale_class({"id": "wooden_crate", "name": "Crate"}) == "medium"

    src_rgba = np.full((128, 128, 4), 255, dtype=np.uint8)
    src_rgba[:, :, :3] = [180, 120, 70]
    src_path = tmp_path / "full_prop.png"
    Image.fromarray(src_rgba, mode="RGBA").save(src_path)

    small_out = tmp_path / "small.png"
    large_out = tmp_path / "large.png"
    generate_world_kit._fit_prop_rgba(src_path, small_out, size=256, pixel_crisp=False, scale_class="small", add_contact_ao=False)
    generate_world_kit._fit_prop_rgba(src_path, large_out, size=256, pixel_crisp=False, scale_class="large", add_contact_ao=False)

    s_arr = np.asarray(Image.open(small_out), dtype=np.uint8)
    l_arr = np.asarray(Image.open(large_out), dtype=np.uint8)
    s_area = int(np.sum(s_arr[:, :, 3] > 200))
    l_area = int(np.sum(l_arr[:, :, 3] > 200))
    assert l_area > s_area * 2.0

    ys_small = np.where(s_arr[:, :, 3] > 200)[0]
    assert int(np.min(ys_small)) >= 60
    assert int(np.max(ys_small)) >= 210

    ao_out = tmp_path / "small_ao.png"
    generate_world_kit._fit_prop_rgba(src_path, ao_out, size=256, pixel_crisp=False, scale_class="small", add_contact_ao=True)
    ao_arr = np.asarray(Image.open(ao_out), dtype=np.uint8)
    assert int(np.sum(ao_arr[220:, :, 3] > 0)) >= int(np.sum(s_arr[220:, :, 3] > 0))


def test_generate_world_kit_prompts_pbr20_refs_and_material_invalidation(tmp_path: Path, monkeypatch: Any) -> None:
    worlds_root = tmp_path / "worlds"
    projects_root = tmp_path / "projects"
    jobs_root = tmp_path / "jobs"
    for p in (worlds_root, projects_root, jobs_root):
        p.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(generate_world_kit, "WORLDS_ROOT", worlds_root)
    monkeypatch.setattr(generate_world_kit, "PROJECTS_ROOT", projects_root)
    monkeypatch.setattr(generate_world_kit, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(generate_world_kit, "CHARACTERS_ROOT", tmp_path / "chars")
    monkeypatch.setattr(generate_world_kit, "UI_KITS_ROOT", tmp_path / "ui")
    monkeypatch.setattr(generate_world_kit, "VFX_ROOT", tmp_path / "vfx")
    monkeypatch.setattr(generate_world_kit, "DIR_KITS_ROOT", tmp_path / "dirs")

    world_kit.create_world_kit(
        worlds_root,
        name="Side Cavern",
        kit_id="side_cavern",
        perspective="side_scroller",
        tile_size=64,
        pixel_crisp=False,
        props=[{"id": "prop_lantern", "name": "Small Hanging Lantern", "prompt": "iron cavern lantern"}],
        generate_gpu=False,
    )
    kdir = worlds_root / "side_cavern"
    stale_mat = kdir / "_materials" / "world_component__tile_primary"
    stale_mat.mkdir(parents=True, exist_ok=True)
    (stale_mat / "albedo.png").write_bytes(b"stale")

    captured_manifests: list[dict[str, Any]] = []

    def _fake_studio_batch(cli_args: list[str]) -> None:
        manifest_path = Path(cli_args[0])
        summary_out_path = Path(cli_args[cli_args.index("--summary-out") + 1])
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        captured_manifests.append(manifest)

        raw_dir = kdir / "_mock_raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        stills: list[dict[str, Any]] = []
        for it in manifest.get("stills", []):
            nm = str(it["name"])
            src = _make_textured_source(256, 256)
            raw_p = raw_dir / f"{nm}_raw.png"
            src.save(raw_p)
            cut_p = raw_dir / f"{nm}_cut.png"
            src.convert("RGBA").save(cut_p)
            stills.append({"name": nm, "raw_png": str(raw_p), "cutout_png": str(cut_p)})
        summary_out_path.parent.mkdir(parents=True, exist_ok=True)
        summary_out_path.write_text(json.dumps({"stills": stills}), encoding="utf-8")

    monkeypatch.setattr(generate_world_kit, "_run_studio_batch", _fake_studio_batch)

    summary_out = kdir / "batch_summary.json"
    res = generate_world_kit.run_generation(
        "side_cavern",
        only=["tile_primary", "tile_secondary", "prop_lantern"],
        seed=12101,
        tier="pbr20",
        job_id="job_test",
        summary_out=summary_out,
    )
    assert res is not None
    assert not stale_mat.exists(), "Stale _materials cache must be invalidated when regenerating component"
    assert len(captured_manifests) == 1

    first_items = {it["name"]: it for it in captured_manifests[0]["stills"]}
    tile_prompt = str(first_items["tile_primary"]["prompt"]).lower()
    assert ("cross-section" in tile_prompt or "side-scroller" in tile_prompt)
    assert "top-down" not in tile_prompt

    # Second run only for prop_lantern with active style reference under pbr20:
    ref_img = kdir / "style_ref.png"
    _make_textured_source(128, 128).save(ref_img)

    def _fake_compile_directives(proj: Any, *, asset_category: str = "", roots: Any = None) -> dict[str, Any]:
        return {
            "active": True,
            "prompt_prefix": "painted cavern",
            "prompt_suffix": "",
            "negative_append": "",
            "reference_paths": [str(ref_img)],
            "outline_ops": {"outline_px": 2, "outline_color": "#141820"},
            "palette_lock_ops": None,
            "style_lora": None,
        }

    monkeypatch.setattr(generate_world_kit.style_guide, "compile_style_directives", _fake_compile_directives)
    captured_manifests.clear()
    generate_world_kit.run_generation(
        "side_cavern",
        only=["prop_lantern"],
        seed=12102,
        tier="pbr20",
        job_id="job_test_2",
        summary_out=summary_out,
    )
    assert len(captured_manifests) == 1
    prop_item = captured_manifests[0]["stills"][0]
    assert prop_item["ref1"] == str(ref_img)
    assert prop_item["quant"] == "q6"
    assert int(prop_item["steps"]) == 20
    assert float(prop_item["cfg"]) == 3.5
    assert prop_item["noLightning"] is True
    # pixel_crisp=False and line_style != pixel_outline/ink_bold -> outlineOps not forced on painterly props
    assert "outlineOps" not in prop_item


def test_godot_tileset_terrain_bits_parallax_and_export_validator(tmp_path: Path) -> None:
    tres = world_kit_exporters.build_godot_tileset_tres(
        "res://world",
        64,
        perspective="top_down",
        has_blob=True,
        has_iso=False,
        collision_enabled=True,
    )
    assert "terrain_set_0/mode = 0" in tres
    assert 'terrain_set_0/terrain_0/name = "PrimaryGround"' in tres
    assert "terrain_set = 0" in tres
    assert "terrains_peering_bit/" in tres

    worlds_root = tmp_path / "worlds"
    packs_root = tmp_path / "packs"
    worlds_root.mkdir(parents=True)
    packs_root.mkdir(parents=True)

    kit_id = "test_meadow"
    world_kit.create_world_kit(
        worlds_root,
        name="Test Meadow",
        kit_id=kit_id,
        perspective="side_scroller",
        tile_size=64,
        pixel_crisp=False,
        backdrop_prompt="misty green meadow mountains",
        props=[],
        generate_gpu=False,
    )
    kdir = worlds_root / kit_id
    p_im = _make_textured_source(64, 64)
    s_im = Image.new("RGB", (64, 64), (70, 50, 40))
    (kdir / "assets" / "tiles").mkdir(parents=True, exist_ok=True)
    p_im.save(kdir / "assets" / "tiles" / "tile_primary.png")
    s_im.save(kdir / "assets" / "tiles" / "tile_secondary.png")
    world_kit.build_blob_autotile_atlas(p_im, s_im, 64, perspective="side_scroller").save(
        kdir / "assets" / "tiles" / "atlas_blob.png"
    )
    world_kit.make_horizontal_seamless_backdrop(_make_textured_source(256, 128), 256, 128).save(
        kdir / "assets" / "backdrop" / "backdrop_parallax.png"
    )
    kit_data = world_kit.get_world_kit(worlds_root, kit_id)
    assert kit_data is not None
    for comp in kit_data["components"]:
        comp["status"] = "ready"
    world_kit.save_world_kit_raw(worlds_root, kit_data)

    exp = world_kit_exporters.export_world_kit_pack(
        worlds_root,
        packs_root,
        kit_id,
        target_engine="godot4",
    )
    zip_path = packs_root / f"{exp['pack_id']}.zip"
    assert zip_path.exists()

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        tscn_name = next(n for n in names if n.endswith("world_demo.tscn"))
        tscn_text = zf.read(tscn_name).decode("utf-8")
        assert 'type="Parallax2D"' in tscn_text
        assert "z_index = -10" in tscn_text
        assert "scroll_scale = Vector2(0.25, 0.15)" in tscn_text
        assert 'name="Backdrop"' in tscn_text

    val = export_validator.validate_export_pack(zip_path)
    assert val.get("ok") is True
    assert not val.get("errors"), f"Export validator errors: {val.get('errors')}"
