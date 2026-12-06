"""v1.0.1 Regression & Acceptance Suite for Production Fighter Bug Report (GAS-01 through GAS-07)."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
from typing import Any
import zipfile

import numpy as np
from PIL import Image, ImageDraw
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studio_mcp import server as mcp_server  # noqa: E402
from studio_runtime import (  # noqa: E402
    animation_timeline,
    export_validator,
    pixel_editor,
    refinement,
    sprite_sheet_ingest,
    version_history,
)
from studio_ui import server as ui_server  # noqa: E402


def _make_roots(tmp_path: Path) -> dict[str, Path]:
    roots = {
        "jobs_root": tmp_path / "studio_jobs",
        "worlds_root": tmp_path / "world_kits",
        "vfx_root": tmp_path / "vfx_kits",
        "ui_kits_root": tmp_path / "ui_kits",
        "dir_kits_root": tmp_path / "directional_characters",
        "packs_root": tmp_path / "packs",
    }
    for p in roots.values():
        p.mkdir(parents=True, exist_ok=True)
    return roots


def _make_strip_sheet(path: Path, n_frames: int, cell_w: int = 96, cell_h: int = 96, *, cols: int = 0, add_fragment_on_1: bool = False) -> Path:
    eff_cols = cols if cols > 0 else min(8, n_frames)
    eff_rows = (n_frames + eff_cols - 1) // eff_cols
    sheet = Image.new("RGBA", (cell_w * eff_cols, cell_h * eff_rows), (0, 0, 0, 0))
    for i in range(n_frames):
        r_i, c_i = divmod(i, eff_cols)
        fr = Image.new("RGBA", (cell_w, cell_h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(fr)
        # Body + dark interior ink line
        dr.rectangle([28, 22, 68, 84], fill=(90, 140, 210, 255), outline=(18, 20, 28, 255), width=2)
        dr.line([(48, 28), (48, 78)], fill=(15, 16, 22, 255), width=3)
        if add_fragment_on_1 and i == 1:
            # Conspicuous bright-red neighbor bleed fragment near top-left
            dr.rectangle([4, 6, 18, 20], fill=(250, 20, 20, 255))
        sheet.alpha_composite(fr, (c_i * cell_w, r_i * cell_h))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, "PNG")
    return path


def _parse_tres_clip_schedule(tres_txt: str) -> tuple[float, list[float]]:
    m_speed = re.search(r'"speed"\s*:\s*(-?\d+(?:\.\d+)?)', tres_txt)
    assert m_speed is not None
    speed = float(m_speed.group(1))
    durs = [float(x) for x in re.findall(r'"duration"\s*:\s*(-?\d+(?:\.\d+)?)', tres_txt)]
    return speed, durs


def test_gas01_gas02_long_holds_trimmed_equivalence_and_validator_corruption_catch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    roots = _make_roots(tmp_path)
    monkeypatch.setattr(ui_server, "JOBS_ROOT", roots["jobs_root"])
    monkeypatch.setattr(ui_server, "PACKS_ROOT", roots["packs_root"])

    # Exact GAS-01 reproduction fixture: 18 frames, ticks [2..67] = 117 ticks (1.950s @ 60Hz), timeline FPS 24
    ticks_18 = [2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 8, 3, 3, 3, 6, 67]
    assert sum(ticks_18) == 117
    src_sheet = _make_strip_sheet(tmp_path / "throw_18f.png", len(ticks_18), 96, 96, cols=6)

    job_dir = roots["jobs_root"] / "20261206_140000_throw"
    with Image.open(src_sheet) as sh_im:
        ing = sprite_sheet_ingest.ingest_sprite_sheet_animation(
            job_dir,
            sh_im,
            anim_name="human_forward_throw_paired_18f_v01",
            cols=6,
            rows=3,
            fps=24,
            tick_rate=60,
            frame_durations_ticks=ticks_18,
            loop=False,
            cleanup_preset="preserve_authored_alpha",
        )
    assert ing["total_ticks"] == 117

    # Also test extreme 240-tick (4.0s) hold via save_timeline + explicit rejection of invalid <=0 multiplier
    target = {"target_type": "job_animation", "source_id": job_dir.name, "item_id": "human_forward_throw_paired_18f_v01"}
    tl = animation_timeline.get_timeline(roots, target)
    assert tl["frame_durations"]["17"] == pytest.approx(26.8, abs=1e-4)  # NOT clamped to 16.0!

    with pytest.raises(ValueError, match="Unsupported frame_durations"):
        animation_timeline.save_timeline(roots, target, {"fps": 24, "frame_durations": {"0": -1.0}})

    # Export untrimmed, trimmed, AND combined character pack and assert timing equivalence + validator pass
    pack_untrimmed = ui_server._export_pack_sync(
        job_id=job_dir.name,
        asset_ids=None,
        pack_name="throw_untrimmed",
        approved_only=False,
        include_godot=True,
        include_aseprite=True,
        trim_atlas=False,
    )
    pack_trimmed = ui_server._export_pack_sync(
        job_id=job_dir.name,
        asset_ids=None,
        pack_name="throw_trimmed",
        approved_only=False,
        include_godot=True,
        include_aseprite=True,
        trim_atlas=True,
    )
    pack_char_combined = ui_server._export_character_pack_sync(
        character_name="Throw Fighter",
        sources=[{"jobId": job_dir.name}],
        approved_only=False,
        include_godot=True,
        include_aseprite=True,
        trim_atlas=True,
    )
    assert len([f for f in pack_char_combined["godot_files"] if f.endswith(".tres")]) >= 2

    for pack_res in (pack_untrimmed, pack_trimmed, pack_char_combined):
        zip_p = roots["packs_root"] / f"{pack_res['pack_id']}.zip"
        val = export_validator.validate_export_pack(zip_p)
        assert val["valid"] is True, f"Validator failed on {pack_res['pack_id']}: {val['errors']}"

        with zipfile.ZipFile(zip_p, "r") as zf:
            tres_files = [n for n in zf.namelist() if n.endswith(".tres")]
            assert len(tres_files) >= 1
            for tf in tres_files:
                speed, durs = _parse_tres_clip_schedule(zf.read(tf).decode("utf-8"))
                assert len(durs) == 18
                secs = [d / speed for d in durs]
                expected_secs = [t / 60.0 for t in ticks_18]
                for idx, (got_s, exp_s) in enumerate(zip(secs, expected_secs)):
                    assert got_s == pytest.approx(exp_s, abs=1e-4), f"{tf} frame {idx}: {got_s} != {exp_s}"
                assert sum(secs) == pytest.approx(1.950, abs=1e-3)
                assert secs[-1] == pytest.approx(67.0 / 60.0, abs=1e-4)  # 1.116667s, NOT 0.666667s!

    # GAS-01 acceptance: deliberately corrupting the 67-tick hold to 16.0 inside .tres MUST fail validate_export_pack
    good_zip = roots["packs_root"] / f"{pack_untrimmed['pack_id']}.zip"
    corrupt_zip = tmp_path / "corrupted_hold.zip"
    with zipfile.ZipFile(good_zip, "r") as zin, zipfile.ZipFile(corrupt_zip, "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename.endswith("_frames.tres") and "character_frames" not in item.filename:
                txt = data.decode("utf-8").replace('"duration": 26.8', '"duration": 16.0')
                data = txt.encode("utf-8")
            zout.writestr(item, data)

    bad_val = export_validator.validate_export_pack(corrupt_zip)
    assert bad_val["valid"] is False
    assert any("playback schedule mismatch" in e for e in bad_val["errors"])


def test_gas03_gas05_gas06_review_cache_invalidation_compact_idempotent_and_live_alphabbox(
    tmp_path: Path,
) -> None:
    roots = _make_roots(tmp_path)
    src_sheet = _make_strip_sheet(tmp_path / "frag_sheet.png", 4, 80, 96, add_fragment_on_1=True)
    job_dir = roots["jobs_root"] / "20261206_140500_frag"

    with Image.open(src_sheet) as sh_im:
        ing = sprite_sheet_ingest.ingest_sprite_sheet_animation(
            job_dir,
            sh_im,
            anim_name="hero_slash",
            cols=4,
            rows=1,
            fps=12,
            tick_rate=60,
            cleanup_preset="preserve_authored_alpha",
        )
    assert ing["frame_count"] == 4

    # GAS-06: Initial registered alphaBbox matches actual saved frame_001.png bounds
    aj0 = json.loads((job_dir / "hero_slash_animation.json").read_text(encoding="utf-8"))
    with Image.open(job_dir / "hero_slash_frames" / "frame_001.png") as f1_before:
        assert aj0["frames"][1]["alphaBbox"] == refinement._compute_alpha_bbox(f1_before)
        assert "sourceAlphaBbox" in aj0["frames"][1]

    # Render initial review -> fragment exists
    rev1 = sprite_sheet_ingest.render_animation_review(
        roots["jobs_root"], job_dir.name, "hero_slash", include_video=True
    )
    contact_p = job_dir / rev1["contact_file"]
    assert contact_p.is_file()
    sha_before = rev1["contact_sha256"]

    # Remove the red fragment on frame 1 via apply_pixel_edit_to_target (compact + idempotent operation_id)
    with Image.open(job_dir / "hero_slash_frames" / "frame_001.png") as f1_im:
        cleaned_f1 = f1_im.convert("RGBA")
    arr = np.asarray(cleaned_f1, dtype=np.uint8).copy()
    arr[:24, :24] = 0  # erase top-left red bleed fragment completely
    cleaned_im = Image.fromarray(arr, "RGBA")

    target = {"target_type": "job_animation", "source_id": job_dir.name, "item_id": "hero_slash"}
    pe_res = pixel_editor.apply_pixel_edit_to_target(
        roots,
        target,
        {
            "frameIndex": 1,
            "canvasPngB64": pixel_editor._encode_png_b64(cleaned_im),
        },
        include_images=False,
        operation_id="op_clean_frag_f1",
    )
    # GAS-05: Compact response omits multi-MB base64 blobs and supports safe idempotent replay
    assert "current_png_b64" not in pe_res
    assert "frame_thumbs_b64" not in pe_res
    assert pe_res["diff_metrics"]["changed_pixels"] > 0
    assert pe_res["idempotent_replay"] is False
    ver_after_first = pe_res["total_versions"]

    replay_res = pixel_editor.apply_pixel_edit_to_target(
        roots,
        target,
        {"frameIndex": 1, "canvasPngB64": pixel_editor._encode_png_b64(cleaned_im)},
        include_images=False,
        operation_id="op_clean_frag_f1",
    )
    assert replay_res["idempotent_replay"] is True
    assert replay_res["total_versions"] == ver_after_first

    # GAS-03: Stale review contact sheet was invalidated on edit, and re-rendering reflects edited frame without re-ingest!
    assert not contact_p.exists()
    rev2 = sprite_sheet_ingest.render_animation_review(
        roots["jobs_root"], job_dir.name, "hero_slash", include_video=True
    )
    assert rev2["contact_sha256"] != sha_before
    assert rev2["frame_sha256s"][1] == refinement._hash_rgba_image(cleaned_im)

    # GAS-06: Upscale 2x recomputes alphaBbox to match final 2x PNG dimensions
    up_res = sprite_sheet_ingest.upscale_animation_frames(
        roots["jobs_root"], job_dir.name, "hero_slash", scale_factor=2, mode="pixel_nearest"
    )
    assert up_res["ok"] is True
    aj_up = json.loads((job_dir / "hero_slash_animation.json").read_text(encoding="utf-8"))
    for idx in range(4):
        with Image.open(job_dir / "hero_slash_frames" / f"frame_{idx:03d}.png") as up_fr:
            assert aj_up["frames"][idx]["alphaBbox"] == refinement._compute_alpha_bbox(up_fr)


def test_gas04_gas07_outline_modes_schema_parity_and_bounded_cleanup_protection(
    tmp_path: Path,
) -> None:
    # GAS-04: 1:1 schema parity between MCP refine_asset.outline_mode and runtime ALLOWED_OUTLINE_MODES
    refine_tool = next(t for t in mcp_server.TOOLS if t["name"] == "refine_asset")
    mcp_enum = tuple(refine_tool["inputSchema"]["properties"]["outline_mode"]["enum"])
    assert set(mcp_enum) == set(refinement.ALLOWED_OUTLINE_MODES)
    assert "inner" in mcp_enum and "both" in mcp_enum

    roots = _make_roots(tmp_path)
    jdir = roots["jobs_root"] / "20261206_141000_still"
    jdir.mkdir(parents=True)
    sprite_p = jdir / "fighter_concept_nvfp4_s1_rgba_128.png"

    im = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    dr.rectangle([32, 24, 95, 104], fill=(210, 175, 145, 255))
    # Dark interior ink line down center
    dr.rectangle([62, 30, 66, 98], fill=(18, 18, 24, 255))
    im.save(sprite_p, "PNG")
    orig_bbox = refinement._compute_alpha_bbox(im)

    target = {"target_type": "job_still", "source_id": jdir.name, "item_id": "fighter"}

    # Invalid outline_mode MUST raise ValueError (never silently fall back to "outer")
    with pytest.raises(ValueError, match="Unsupported outline_mode"):
        refinement.apply_target(roots, target, {"outline_px": 2, "outline_mode": "nonexistent_mode"})

    # outline_mode="inner" paints inside silhouette WITHOUT expanding alpha_bbox
    res_inner = refinement.apply_target(
        roots,
        target,
        {"outline_px": 2, "outline_mode": "inner", "outline_color": "#112233"},
        include_images=False,
    )
    assert res_inner["effective_ops"]["outline_mode"] == "inner"
    assert res_inner["alpha_bbox"] == orig_bbox  # zero outer silhouette growth!
    with Image.open(sprite_p) as inner_im:
        assert inner_im.getpixel((32, 50))[:3] == (0x11, 0x22, 0x33)
        assert inner_im.getpixel((31, 50))[3] == 0

    refinement.revert_target(roots, target)

    # GAS-07: region_box guarantees unselected pixels outside [x0, y0, x1, y1] remain byte-identical
    before_bytes = Image.open(sprite_p).convert("RGBA")
    rbox = [30, 20, 64, 64]  # top-left quadrant only
    res_bounded = refinement.apply_target(
        roots,
        target,
        {"alpha_erode_px": 2, "protect_interior_ink": True, "region_box": rbox},
        include_images=False,
    )
    assert res_bounded["diff_metrics"]["unselected_pixels_modified"] == 0
    assert res_bounded["diff_metrics"]["changed_pixels"] > 0
    with Image.open(sprite_p) as after_bounded:
        b_arr = np.asarray(before_bytes, dtype=np.uint8)
        a_arr = np.asarray(after_bounded.convert("RGBA"), dtype=np.uint8)
        mask_out = np.ones((128, 128), dtype=bool)
        mask_out[20:64, 30:64] = False
        assert np.array_equal(b_arr[mask_out], a_arr[mask_out])


def test_v102_undo_redo_restore_syncs_frame_pngs_boards_and_review_media(
    tmp_path: Path,
) -> None:
    roots = _make_roots(tmp_path)
    src_sheet = _make_strip_sheet(tmp_path / "combo_sheet.png", 4, 80, 96, add_fragment_on_1=True)
    job_dir = roots["jobs_root"] / "20261206_145000_undo_sync"

    with Image.open(src_sheet) as sh_im:
        sprite_sheet_ingest.ingest_sprite_sheet_animation(
            job_dir,
            sh_im,
            anim_name="hero_combo",
            cols=4,
            rows=1,
            fps=12,
            tick_rate=60,
            cleanup_preset="preserve_authored_alpha",
        )

    f1_path = job_dir / "hero_combo_frames" / "frame_001.png"
    with Image.open(f1_path) as f1_orig_im:
        orig_f1_rgba = f1_orig_im.convert("RGBA")
        orig_f1_sha = refinement._hash_rgba_image(orig_f1_rgba)

    rev_v0 = sprite_sheet_ingest.render_animation_review(
        roots["jobs_root"], job_dir.name, "hero_combo", include_video=True
    )
    contact_path = job_dir / rev_v0["contact_file"]
    video_path = job_dir / rev_v0["video_file"]
    assert contact_path.is_file() and video_path.is_file()
    assert rev_v0["frame_sha256s"][1] == orig_f1_sha

    # Edit frame 1 (remove top-left red fragment) -> creates v001_pixel_edit
    arr = np.asarray(orig_f1_rgba, dtype=np.uint8).copy()
    arr[:24, :24] = 0
    edited_f1_im = Image.fromarray(arr, "RGBA")
    edited_f1_sha = refinement._hash_rgba_image(edited_f1_im)
    assert edited_f1_sha != orig_f1_sha

    target = {"target_type": "job_animation", "source_id": job_dir.name, "item_id": "hero_combo"}
    pixel_editor.apply_pixel_edit_to_target(
        roots,
        target,
        {"frameIndex": 1, "canvasPngB64": pixel_editor._encode_png_b64(edited_f1_im)},
        include_images=False,
        operation_id="op_v102_edit_f1",
    )
    rev_v1 = sprite_sheet_ingest.render_animation_review(
        roots["jobs_root"], job_dir.name, "hero_combo", include_video=True
    )
    assert contact_path.is_file() and video_path.is_file()
    assert rev_v1["frame_sha256s"][1] == edited_f1_sha

    # Undo -> MUST restore hero_combo_frames/frame_001.png AND invalidate stale v1 review files
    undo_res = version_history.undo_target(roots, target, include_images=False)
    assert undo_res["undone"] is True
    assert not contact_path.exists()
    assert not video_path.exists()
    with Image.open(f1_path) as f1_after_undo:
        assert refinement._hash_rgba_image(f1_after_undo) == orig_f1_sha

    rev_after_undo = sprite_sheet_ingest.render_animation_review(
        roots["jobs_root"], job_dir.name, "hero_combo", include_video=True
    )
    assert rev_after_undo["frame_sha256s"][1] == orig_f1_sha
    assert rev_after_undo["contact_sha256"] == rev_v0["contact_sha256"]

    # Redo -> MUST restore edited frame_001.png AND invalidate the undo review files
    redo_res = version_history.redo_target(roots, target, include_images=False)
    assert redo_res["redone"] is True
    assert not contact_path.exists()
    assert not video_path.exists()
    with Image.open(f1_path) as f1_after_redo:
        assert refinement._hash_rgba_image(f1_after_redo) == edited_f1_sha

    # Drop frame 3 via refine_asset (4 frames -> 3 frames), then restore v000_original (3 frames -> 4 frames)
    refinement.apply_target(roots, target, {"drop_frames": [3]}, include_images=False)
    assert not (job_dir / "hero_combo_frames" / "frame_003.png").exists()
    restored_res = version_history.restore_version(roots, target, "v000_original", include_images=False)
    assert restored_res["restored"] is True
    assert (job_dir / "hero_combo_frames" / "frame_003.png").is_file()
    with Image.open(f1_path) as f1_after_restore:
        assert refinement._hash_rgba_image(f1_after_restore) == orig_f1_sha


def test_v102_operation_receipt_crash_recovery_across_failure_windows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    roots = _make_roots(tmp_path)
    src_sheet = _make_strip_sheet(tmp_path / "recover_sheet.png", 4, 80, 96)
    job_dir = roots["jobs_root"] / "20261206_145500_recover"

    with Image.open(src_sheet) as sh_im:
        sprite_sheet_ingest.ingest_sprite_sheet_animation(
            job_dir,
            sh_im,
            anim_name="hero_dash",
            cols=4,
            rows=1,
            fps=12,
            tick_rate=60,
            cleanup_preset="preserve_authored_alpha",
        )

    target = {"target_type": "job_animation", "source_id": job_dir.name, "item_id": "hero_dash"}
    f0_path = job_dir / "hero_dash_frames" / "frame_000.png"
    with Image.open(f0_path) as f0_init:
        bbox_init = refinement._compute_alpha_bbox(f0_init)

    # Window 1 (Codex exact repro): failure while saving _op_receipts.json AFTER image + version committed.
    # Use cumulative pixel_outline (-1px x0 per bake) so a double-apply would expand -2px and add a 3rd version!
    real_save_receipt = refinement._save_op_receipt
    fail_once = {"triggered": False}

    def _flaky_save_receipt(backup_dir: Path, op_id: str, receipt: dict[str, Any]) -> None:
        if not fail_once["triggered"]:
            fail_once["triggered"] = True
            raise OSError("simulated failure saving operation receipt")
        real_save_receipt(backup_dir, op_id, receipt)

    monkeypatch.setattr(refinement, "_save_op_receipt", _flaky_save_receipt)

    outline_payload = {"frameIndex": 0, "ops": {"pixel_outline": {"enabled": True, "mode": "4neighbor", "color": "#FF00FF"}}}
    with pytest.raises(OSError, match="simulated failure saving operation receipt"):
        pixel_editor.apply_pixel_edit_to_target(
            roots,
            target,
            outline_payload,
            include_images=False,
            operation_id="op_outline_once",
        )

    # Retry with the same operation_id -> MUST recognize completed op from version_history without double-outlining!
    retry_1 = pixel_editor.apply_pixel_edit_to_target(
        roots,
        target,
        outline_payload,
        include_images=False,
        operation_id="op_outline_once",
    )
    assert retry_1["idempotent_replay"] is True
    assert retry_1["recovered_from"] == "version_history"
    assert retry_1["total_versions"] == 2  # v000_original + v001_pixel_edit ONLY
    with Image.open(f0_path) as f0_outlined:
        bbox_after_1 = refinement._compute_alpha_bbox(f0_outlined)
        assert bbox_after_1[0] == bbox_init[0] - 1  # expanded 1px, NOT 2px!

    # Window 2: failure inside version_history.record_version AFTER live image files committed on disk.
    real_record_version = version_history.record_version
    fail_ver = {"triggered": False}

    def _flaky_record_version(ctx: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        if not fail_ver["triggered"]:
            fail_ver["triggered"] = True
            raise OSError("simulated failure recording version")
        return real_record_version(ctx, **kwargs)

    monkeypatch.setattr(version_history, "record_version", _flaky_record_version)

    with pytest.raises(OSError, match="simulated failure recording version"):
        pixel_editor.apply_pixel_edit_to_target(
            roots,
            target,
            outline_payload,
            include_images=False,
            operation_id="op_outline_journal",
        )

    # Retry with same operation_id -> MUST roll forward from _op_journal without outlining a second time!
    retry_2 = pixel_editor.apply_pixel_edit_to_target(
        roots,
        target,
        outline_payload,
        include_images=False,
        operation_id="op_outline_journal",
    )
    assert retry_2["idempotent_replay"] is True
    assert retry_2["recovered_from"] == "op_journal"
    assert retry_2["total_versions"] == 3
    with Image.open(f0_path) as f0_outlined2:
        bbox_after_2 = refinement._compute_alpha_bbox(f0_outlined2)
        assert bbox_after_2[0] == bbox_after_1[0] - 1  # expanded 1px once, NOT 2px!

    # Window 3: mid-write crash after frame_000.png changed, BEFORE primary hero_dash_sheet.png is saved.
    real_px_save = pixel_editor._save_png_atomic
    fail_sheet = {"triggered": False}

    def _flaky_px_save(im: Image.Image, path: Path) -> None:
        if not fail_sheet["triggered"] and path.name == "hero_dash_sheet.png":
            fail_sheet["triggered"] = True
            raise OSError("simulated mid-write crash before sheet commit")
        real_px_save(im, path)

    monkeypatch.setattr(pixel_editor, "_save_png_atomic", _flaky_px_save)

    with pytest.raises(OSError, match="simulated mid-write crash before sheet commit"):
        pixel_editor.apply_pixel_edit_to_target(
            roots,
            target,
            outline_payload,
            include_images=False,
            operation_id="op_midwrite_outline",
        )

    # Retry -> MUST roll back partial frame_000.png to pre_cursor and apply 1px outline cleanly once!
    retry_3 = pixel_editor.apply_pixel_edit_to_target(
        roots,
        target,
        outline_payload,
        include_images=False,
        operation_id="op_midwrite_outline",
    )
    assert retry_3["idempotent_replay"] is False
    assert retry_3["total_versions"] == 4
    with Image.open(f0_path) as f0_final, Image.open(job_dir / "hero_dash_sheet.png") as sh_final:
        bbox_final = refinement._compute_alpha_bbox(f0_final)
        assert bbox_final[0] == bbox_after_2[0] - 1  # -1px once, NOT -2px!
        cell0 = sh_final.convert("RGBA").crop((0, 0, f0_final.width, f0_final.height))
        assert refinement._hash_rgba_image(cell0) == refinement._hash_rgba_image(f0_final)
