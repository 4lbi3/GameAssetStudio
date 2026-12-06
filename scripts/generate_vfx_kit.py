#!/usr/bin/env python3
"""Generate GPU VFX core sprite and evolve multi-frame Wan 2.2 video or fast kinematics flipbooks."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any
import uuid

from PIL import Image

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from scripts import studio as studio_cli  # noqa: E402
from studio_runtime import projects, style_guide, vfx_kit  # noqa: E402

OUTPUT_ROOT = STUDIO_ROOT / "output"
PROJECTS_ROOT = OUTPUT_ROOT / "projects"
VFX_ROOT = OUTPUT_ROOT / "vfx_kits"
JOBS_ROOT = OUTPUT_ROOT / "studio_jobs"
CHARACTERS_ROOT = OUTPUT_ROOT / "characters"
WORLDS_ROOT = OUTPUT_ROOT / "world_kits"
UI_KITS_ROOT = OUTPUT_ROOT / "ui_kits"
DIR_KITS_ROOT = OUTPUT_ROOT / "directional_characters"
PROFILES_DIR = STUDIO_ROOT / "profiles"
STUDIO_PY = STUDIO_ROOT / "scripts" / "studio.py"


def _run_studio_batch(cli_args: list[str]) -> None:
    rc = studio_cli.main(["batch", *cli_args])
    sys.stdout.flush()
    if rc != 0:
        raise RuntimeError(f"studio batch failed with exit code {rc}")

_EFFECT_MOTION_HINTS: dict[str, str] = {
    "burst": "explosive radial energy flare rapidly expanding outward with curling shockwave tendrils, flying sparks, and natural dissipation, static camera, isolated on pure pitch-black void",
    "slash": "rapid sweeping crescent blade energy arc cutting swiftly with trailing dynamic sparks and fading ribbon wake, static camera, isolated on pure pitch-black void",
    "aura_loop": "smoothly continuous swirling energy vortex ring rotating and pulsing steadily with orbiting motes, static camera, isolated on pure pitch-black void",
    "projectile": "surging dynamic energy bolt flickering forward with undulating plasma and ember trail turbulence, static camera, isolated on pure pitch-black void",
    "smoke_plume": "turbulent billowing volumetric stylized smoke puffs rising, curling outward, and thinning softly, static camera, isolated on clean solid dark backdrop",
}


def _generate_wan22_vfx_frames(
    hero_path: Path,
    kit: dict[str, Any],
    *,
    seed: int,
    px_hint: str,
    vfx_directives: dict[str, Any] | None = None,
) -> tuple[list[Image.Image], str, float]:
    """Run Wan 2.2 14B 4-step LightX2V video synthesis on the GPU to produce genuinely evolving VFX frames."""
    base_url = os.environ.get("COMFYUI_URL", studio_cli.DEFAULT_URL).rstrip("/")
    studio_cli.http_json(f"{base_url}/system_stats", timeout=10)
    studio_cli.free_comfy_memory(base_url, unload_models=True)

    is_loop = bool(kit.get("loop", False))
    anim_mode = "flf2v" if is_loop else "i2v"
    eff = str(kit.get("effect_type") or "burst")
    motion_hint = _EFFECT_MOTION_HINTS.get(eff, _EFFECT_MOTION_HINTS["burst"])
    vfx_prompt = f"{px_hint}{kit['prompt']}, {motion_hint}"
    vfx_neg = (
        "camera shake, zooming camera, panning scene, background room, terrain, characters, "
        "text, watermark, border frame, static frozen frame, duplicate unchanged image"
    )
    if vfx_directives and vfx_directives.get("active"):
        vfx_prompt, vfx_neg = style_guide.inject_style_into_prompt(vfx_prompt, vfx_neg, vfx_directives, using_style_refs=False)
    bg_rgb = (128, 128, 128) if str(kit.get("blend_mode") or "additive") == "alpha" else (0, 0, 0)
    is_px_vfx = bool(kit.get("pixel_crisp", False))
    wan_dim = max(480, 480 if is_px_vfx else 512)
    wan_frames = 13 if is_px_vfx else 17
    wan_shift = 3.0 if is_px_vfx else 5.0

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_root = Path(tmpdir)
        start_im = studio_cli.prepare_anim_frame(
            hero_path, wan_dim, wan_dim, bg_rgb, anchor="center", margin_ratio=0.15
        )
        start_stage = tmp_root / f"vfx_start_{uuid.uuid4().hex[:8]}.png"
        start_im.save(start_stage, "PNG", compress_level=1)
        start_uploaded = studio_cli.upload_image(base_url, start_stage, start_stage.name)
        end_uploaded = start_uploaded if is_loop else None

        prefix = f"vfx_{kit['id']}_wan22_{anim_mode}_s{seed}"
        print(f"[VfxKit] Running Wan 2.2 14B multi-frame VFX ({anim_mode}, {wan_dim}px {wan_frames}f -> {kit['frame_count']}f)...", flush=True)
        if studio_cli._has_studio_batch_nodes(base_url):
            out_files, wan_elapsed = studio_cli.run_wan22_two_phase_clip(
                base_url,
                start_uploaded,
                end_uploaded,
                vfx_prompt,
                vfx_neg,
                seed + 707,
                wan_dim,
                wan_dim,
                wan_frames,
                4,
                1.0,
                wan_shift,
                False,
                prefix,
                easycache=0.0,
                clip_device="default",
                timeout_s=900,
            )
            wan_s = round(wan_elapsed, 2)
        else:
            graph = studio_cli.build_wan22_video_prompt(
                start_uploaded,
                end_uploaded,
                vfx_prompt,
                vfx_neg,
                seed + 707,
                wan_dim,
                wan_dim,
                wan_frames,
                4,
                1.0,
                wan_shift,
                False,
                prefix,
                easycache=0.0,
                clip_device="default",
            )

            tw0 = time.perf_counter()
            resp = studio_cli.http_json(
                f"{base_url}/prompt",
                data={"prompt": graph, "client_id": uuid.uuid4().hex},
                timeout=30,
            )
            entry = studio_cli.wait_for_prompt(base_url, resp["prompt_id"], timeout_s=900)
            wan_s = round(time.perf_counter() - tw0, 2)

            out_files: list[dict[str, Any]] = []
            for node_out in entry.get("outputs", {}).values():
                out_files.extend(node_out.get("images", []))
        if len(out_files) < 2:
            raise RuntimeError(f"Wan 2.2 returned insufficient VFX frames ({len(out_files)})")

        frames: list[Image.Image] = []
        raw_dir = tmp_root / "wan_frames"
        raw_dir.mkdir(parents=True, exist_ok=True)
        for idx, finfo in enumerate(out_files):
            fp = raw_dir / f"wf_{idx:03d}.png"
            studio_cli.download_output_image(base_url, finfo, fp)
            with Image.open(fp) as im:
                frames.append(im.convert("RGB"))
        return frames, anim_mode, wan_s


def _prepare_vfx_still_entry(
    kit: dict[str, Any],
    *,
    seed: int,
    tier: str,
    generation_mode: str,
    job_id: str,
    summary_out: Path | None = None,
) -> dict[str, Any]:
    """Prepare directories, prompt/negative directives, and single still manifest item for one VFX kit."""
    kdir = vfx_kit.safe_vfx_dir(VFX_ROOT, kit["id"])
    blend = str(kit.get("blend_mode") or "additive")
    fsz = int(kit["frame_size"])
    is_px = bool(kit.get("pixel_crisp", False))
    req_gmode = str(generation_mode or "auto").strip().lower()
    if req_gmode == "auto":
        eff_gmode = "fast_kinematics" if is_px else str(kit.get("generation_mode") or "gpu_video").strip().lower()
    else:
        eff_gmode = req_gmode
    if eff_gmode not in vfx_kit.ALLOWED_GENERATION_MODES:
        eff_gmode = "fast_kinematics" if is_px else "gpu_video"

    prof_path = (PROFILES_DIR / "vfx_sprite.json").resolve()
    prof_data = json.loads(prof_path.read_text(encoding="utf-8"))

    ts_utc = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    eff_job_id = str(job_id or "").strip() or f"{ts_utc}_vfx_{kit['id']}"
    jdir = (JOBS_ROOT / eff_job_id).resolve()
    jdir.mkdir(parents=True, exist_ok=True)

    no_lightning = tier != "lightning8"
    steps = 20 if no_lightning else 8
    cfg = 3.5 if no_lightning else 1.0
    easycache = 0.15 if no_lightning else 0.0

    px_hint = "crisp 16-bit pixel art, sharp unblurred pixels, " if is_px else ""
    proj = projects.get_project(PROJECTS_ROOT, str(kit.get("project_id") or "")) if kit.get("project_id") else None
    sg_roots = {
        "projects_root": PROJECTS_ROOT,
        "jobs_root": JOBS_ROOT,
        "chars_root": CHARACTERS_ROOT,
        "worlds_root": WORLDS_ROOT,
        "vfx_root": VFX_ROOT,
        "ui_kits_root": UI_KITS_ROOT,
        "dir_kits_root": DIR_KITS_ROOT,
    }
    d_vfx = style_guide.compile_style_directives(proj, asset_category="vfx", roots=sg_roots, exclude_materials=True)
    vfx_bg_clause = "isolated cleanly on pure pitch-black void background" if blend != "alpha" else "isolated cleanly on solid uniform #1B1E24 dark neutral background"
    prof_neg = str(prof_data.get("negativePrompt") or "")
    base_neg_parts = [p.strip() for p in f"text, watermark, border, UI frame, characters, ground terrain, {prof_neg}".split(",") if p.strip()]
    dedup_base_neg = ", ".join(dict.fromkeys(base_neg_parts))
    vfx_p, vfx_n = style_guide.inject_style_into_prompt(
        f"{px_hint}single centered isolated 2D game visual effect impact, {vfx_bg_clause}, {kit['prompt']}",
        dedup_base_neg,
        d_vfx,
        using_style_refs=False,
    )
    vfx_c1 = style_guide.hex_to_color_phrase(str(kit.get("primary_color") or "")) if kit.get("primary_color") else ""
    vfx_c2 = style_guide.hex_to_color_phrase(str(kit.get("secondary_color") or "")) if kit.get("secondary_color") else ""
    c_terms = [c for c in (vfx_c1, vfx_c2) if c and c not in vfx_p.lower()]
    if c_terms:
        vfx_p = f"{vfx_p}, vivid {' and '.join(c_terms)} VFX colors"
    merged_neg_parts = [p.strip() for p in str(vfx_n or "").split(",") if p.strip()]
    merged_neg = ", ".join(dict.fromkeys(merged_neg_parts))
    still_name = f"vfx_{kit['id']}"
    vfx_item: dict[str, Any] = {
        "name": still_name,
        "out": str(jdir),
        "seed": seed,
        "cutout": "birefnet" if blend == "alpha" else "none",
        "pixelArt": 64 if is_px else 0,
        "prompt": vfx_p,
        "profile": str(prof_path),
        "quant": str(prof_data.get("quant", "nvfp4")),
        "clipDevice": "default",
        "noLightning": no_lightning,
        "steps": steps,
        "cfg": cfg,
        "easyCache": easycache,
        "width": 512 if is_px else int(prof_data.get("width", 768)),
        "height": 512 if is_px else int(prof_data.get("height", 768)),
        "exportSize": 256,
        "padMargin": 12,
        "pixelArtGrid": 64 if is_px else 0,
    }
    if merged_neg:
        vfx_item["negative"] = merged_neg

    return {
        "kit": kit,
        "kdir": kdir,
        "blend": blend,
        "fsz": fsz,
        "is_px": is_px,
        "eff_gmode": eff_gmode,
        "eff_job_id": eff_job_id,
        "jdir": jdir,
        "seed": seed,
        "tier": tier,
        "px_hint": px_hint,
        "d_vfx": d_vfx,
        "prof_path": prof_path,
        "prof_data": prof_data,
        "no_lightning": no_lightning,
        "steps": steps,
        "cfg": cfg,
        "easycache": easycache,
        "still_item": vfx_item,
        "still_name": still_name,
        "summary_path": summary_out or (jdir / "batch_summary.json"),
    }


def _finalize_vfx_entry(
    prep: dict[str, Any],
    rec: dict[str, Any],
    summary_meta: dict[str, Any],
    still_wall: float,
) -> dict[str, Any]:
    """Extract RGBA hero sprite, evolve frames (kinematics or Wan 2.2), run QA, and save VFX kit."""
    t0 = time.perf_counter()
    kit = prep["kit"]
    kdir: Path = prep["kdir"]
    blend: str = prep["blend"]
    fsz: int = prep["fsz"]
    is_px: bool = prep["is_px"]
    eff_job_id: str = prep["eff_job_id"]
    src_str = (rec.get("cutout_png") if blend == "alpha" else None) or rec.get("raw_png")

    hero_path = kdir / "assets" / "hero_vfx.png"
    hero_path.parent.mkdir(parents=True, exist_ok=True)
    if src_str and Path(src_str).is_file():
        with Image.open(src_str) as raw_im:
            hero_rgba = vfx_kit.extract_vfx_rgba(
                raw_im,
                blend_mode=blend,
                target_size=fsz,
                pixel_crisp=is_px,
            )
            hero_rgba.save(hero_path, "PNG")
    else:
        with Image.open(hero_path) as existing_im:
            hero_rgba = existing_im.convert("RGBA")

    wan_frames_generated = 0
    wan_gen_s = 0.0
    if prep["eff_gmode"] == "gpu_video":
        raw_seq, anim_mode, wan_gen_s = _generate_wan22_vfx_frames(
            hero_path, kit, seed=prep["seed"], px_hint=prep["px_hint"], vfx_directives=prep["d_vfx"]
        )
        wan_frames_generated = len(raw_seq)
        synth = vfx_kit.pack_vfx_sequence_frames(
            raw_seq,
            kdir,
            frame_count=int(kit["frame_count"]),
            frame_size=fsz,
            fps=int(kit["fps"]),
            loop=bool(kit["loop"]),
            blend_mode=blend,
            pixel_crisp=is_px,
            effect_type=kit["effect_type"],
            atlas_layout=str(kit.get("atlas_layout") or "strip"),
        )
        kit["generation_mode"] = "gpu_video"
        kit["frame_source"] = f"wan2.2_14b_{anim_mode}"
    else:
        synth = vfx_kit.synthesize_vfx_flipbook(
            hero_rgba,
            kdir,
            effect_type=kit["effect_type"],
            frame_count=int(kit["frame_count"]),
            frame_size=fsz,
            fps=int(kit["fps"]),
            loop=bool(kit["loop"]),
            blend_mode=blend,
            pixel_crisp=is_px,
            primary_color=kit.get("primary_color", "#38BDF8"),
            secondary_color=kit.get("secondary_color", "#FDE68A"),
            atlas_layout=str(kit.get("atlas_layout") or "strip"),
        )
        kit["generation_mode"] = "fast_kinematics"
        kit["frame_source"] = "procedural_kinematics"

    total_wall = round(still_wall + (time.perf_counter() - t0), 2)
    kit["cols"] = synth["cols"]
    kit["rows"] = synth["rows"]
    kit["sheet_file"] = synth["sheet_rel"]
    kit["gif_file"] = synth["gif_rel"]
    kit["frame_files"] = synth["frame_rels"]
    kit["status"] = "ready"
    gen_jobs = list(kit.get("generation_jobs") or [])
    if eff_job_id not in gen_jobs:
        gen_jobs.append(eff_job_id)
    kit["generation_jobs"] = gen_jobs
    kit["gpu_timings"] = {
        "job_id": eff_job_id,
        "tier": prep["tier"],
        "generation_mode": kit["generation_mode"],
        "frame_source": kit["frame_source"],
        "wall_total_s": total_wall,
        "still_wall_s": summary_meta.get("wall_total_s", still_wall),
        "wan_gen_s": wan_gen_s,
        "wan_frames_generated": wan_frames_generated,
        "stills_encode_s": summary_meta.get("stills_encode_s"),
        "stills_avg_s": summary_meta.get("stills_avg_s"),
        "items_count": int(summary_meta.get("stills_count") or 1),
        "reroll_count": summary_meta.get("reroll_count", 0),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    vfx_kit.run_vfx_kit_qa(kdir, kit)
    updated = vfx_kit.save_vfx_kit_raw(VFX_ROOT, kit)
    print(f"[VfxKit] Complete for {kit['id']} ({kit['frame_source']}) in {total_wall}s", flush=True)
    return updated


def run_generation(
    kit_id: str,
    *,
    seed: int = 13101,
    tier: str = "pbr20",
    generation_mode: str = "auto",
    job_id: str = "",
    summary_out: Path | None = None,
) -> dict[str, Any]:
    kit = vfx_kit.get_vfx_kit(VFX_ROOT, kit_id)
    if kit is None:
        raise FileNotFoundError(f"Unknown VFX kit: {kit_id}")
    prep = _prepare_vfx_still_entry(
        kit,
        seed=seed,
        tier=tier,
        generation_mode=generation_mode,
        job_id=job_id,
        summary_out=summary_out,
    )
    still_item = dict(prep["still_item"])
    still_item["name"] = "hero_vfx"
    manifest = {
        "vfxKitId": kit["id"],
        "projectId": kit.get("project_id"),
        "defaults": {
            "profile": str(prep["prof_path"]),
            "quant": str(prep["prof_data"].get("quant", "nvfp4")),
            "clipDevice": "default",
            "noLightning": prep["no_lightning"],
            "steps": prep["steps"],
            "cfg": prep["cfg"],
            "easyCache": prep["easycache"],
            "width": still_item["width"],
            "height": still_item["height"],
            "cutout": still_item["cutout"],
            "exportSize": 256,
            "padMargin": 12,
            "pixelArtGrid": still_item["pixelArtGrid"],
        },
        "stills": [still_item],
    }
    manifest_path = prep["jdir"] / "manifest.json"
    batch_summary_path = prep["summary_path"]
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"[VfxKit] Generating GPU VFX core for {kit['id']} ({prep['blend']}, {kit['effect_type']}, {tier}, mode={prep['eff_gmode']})...", flush=True)
    t0 = time.perf_counter()
    _run_studio_batch([
        str(manifest_path),
        "--two-phase-cond",
        "--batch-size",
        "2",
        "--auto-reroll",
        "1",
        "--async-cutout",
        "--summary-out",
        str(batch_summary_path),
    ])
    still_wall = round(time.perf_counter() - t0, 2)
    summary = json.loads(batch_summary_path.read_text(encoding="utf-8"))
    rec = (summary.get("stills") or [{}])[0]
    return _finalize_vfx_entry(prep, rec, summary, still_wall)


def run_batch_generation(kit_specs: list[dict[str, Any]], *, batch_size: int = 4) -> list[dict[str, Any]]:
    """Coalesce multiple VFX kit hero stills into one micro-batched studio run, then finalize each kit."""
    if not kit_specs:
        return []
    preps: list[dict[str, Any]] = []
    for sp in kit_specs:
        kid = str(sp["kit_id"])
        kit = vfx_kit.get_vfx_kit(VFX_ROOT, kid)
        if kit is None:
            raise FileNotFoundError(f"Unknown VFX kit: {kid}")
        sum_raw = sp.get("summary_out")
        prep = _prepare_vfx_still_entry(
            kit,
            seed=int(sp.get("seed", 13101)),
            tier=str(sp.get("tier") or "pbr20"),
            generation_mode=str(sp.get("generation_mode") or "auto"),
            job_id=str(sp.get("job_id") or ""),
            summary_out=Path(sum_raw) if sum_raw else None,
        )
        preps.append(prep)

    if len(preps) == 1:
        p0 = preps[0]
        return [
            run_generation(
                p0["kit"]["id"],
                seed=p0["seed"],
                tier=p0["tier"],
                generation_mode=p0["eff_gmode"],
                job_id=p0["eff_job_id"],
                summary_out=p0["summary_path"],
            )
        ]

    stage_dir = JOBS_ROOT / "_coalesced_runs" / f"vfx_batch_{uuid.uuid4().hex[:10]}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    try:
        merged_manifest = {
            "coalescedVfxBatch": [p["kit"]["id"] for p in preps],
            "defaults": {"clipDevice": "default"},
            "stills": [p["still_item"] for p in preps],
        }
        manifest_path = stage_dir / "manifest.json"
        merged_summary_path = stage_dir / "batch_summary.json"
        manifest_path.write_text(json.dumps(merged_manifest, indent=2), encoding="utf-8")

        eff_bs = max(1, min(8, int(batch_size or 4)))
        print(f"[VfxBatch] Generating {len(preps)} VFX hero cores in one batch (batch_size={eff_bs})...", flush=True)
        t0 = time.perf_counter()
        _run_studio_batch([
            str(manifest_path),
            "--two-phase-cond",
            "--batch-size",
            str(eff_bs),
            "--auto-reroll",
            "1",
            "--async-cutout",
            "--summary-out",
            str(merged_summary_path),
        ])
        still_wall = round(time.perf_counter() - t0, 2)
        summary = json.loads(merged_summary_path.read_text(encoding="utf-8"))
        rec_by_name = {str(r.get("name") or ""): r for r in (summary.get("stills") or [])}

        updated_kits: list[dict[str, Any]] = []
        per_still_wall = round(still_wall / max(1, len(preps)), 2)
        for prep in preps:
            rec = rec_by_name.get(prep["still_name"]) or {}
            per_sum = {
                **summary,
                "stills": [rec] if rec else [],
                "stills_count": 1,
                "wall_total_s": per_still_wall,
            }
            prep["summary_path"].parent.mkdir(parents=True, exist_ok=True)
            prep["summary_path"].write_text(json.dumps(per_sum, indent=2), encoding="utf-8")
            updated_kits.append(_finalize_vfx_entry(prep, rec, summary, per_still_wall))
        return updated_kits
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate GPU VFX flipbook kit")
    ap.add_argument("kit_id", nargs="?", default="")
    ap.add_argument("--seed", type=int, default=13101)
    ap.add_argument("--tier", choices=["pbr20", "lightning8"], default="pbr20")
    ap.add_argument("--generation-mode", choices=["auto", "gpu_video", "fast_kinematics"], default="auto")
    ap.add_argument("--job-id", default="")
    ap.add_argument("--summary-out", type=Path, default=None)
    ap.add_argument("--batch-spec", type=Path, default=None, help="JSON list of VFX kit specs to batch-generate")
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()
    if args.batch_spec is not None:
        raw_specs = json.loads(args.batch_spec.read_text(encoding="utf-8"))
        specs = raw_specs.get("kits", raw_specs) if isinstance(raw_specs, dict) else list(raw_specs)
        run_batch_generation(specs, batch_size=args.batch_size)
        return 0
    if not args.kit_id:
        ap.error("Provide kit_id or --batch-spec")
    run_generation(
        args.kit_id,
        seed=args.seed,
        tier=args.tier,
        generation_mode=args.generation_mode,
        job_id=args.job_id,
        summary_out=args.summary_out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
