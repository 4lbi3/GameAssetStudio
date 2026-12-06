#!/usr/bin/env python3
"""Generate or revise UI-kit icons and surface textures locally via ComfyUI + BiRefNet."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any

from PIL import Image

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from scripts import studio as studio_cli  # noqa: E402
from studio_runtime import projects, style_guide, ui_kit  # noqa: E402

OUTPUT_ROOT = STUDIO_ROOT / "output"
PROJECTS_ROOT = OUTPUT_ROOT / "projects"
UI_KITS_ROOT = OUTPUT_ROOT / "ui_kits"
JOBS_ROOT = OUTPUT_ROOT / "studio_jobs"
CHARACTERS_ROOT = OUTPUT_ROOT / "characters"
WORLDS_ROOT = OUTPUT_ROOT / "world_kits"
VFX_ROOT = OUTPUT_ROOT / "vfx_kits"
DIR_KITS_ROOT = OUTPUT_ROOT / "directional_characters"
PROFILES_DIR = STUDIO_ROOT / "profiles"
STUDIO_PY = STUDIO_ROOT / "scripts" / "studio.py"


def _run_studio_batch(cli_args: list[str]) -> None:
    rc = studio_cli.main(["batch", *cli_args])
    sys.stdout.flush()
    if rc != 0:
        raise RuntimeError(f"studio batch failed with exit code {rc}")


def _fit_rgba_icon(src_path: Path, dest_path: Path, size: int, *, pixel_crisp: bool = False) -> None:
    """Center transparent cutout icon into exact square RGBA canvas without distortion."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    pad = max(6, round(size * 0.06))
    box = max(8, size - pad * 2)
    resample = Image.Resampling.NEAREST if pixel_crisp else Image.Resampling.LANCZOS
    with Image.open(src_path) as raw:
        im = raw.convert("RGBA")
        bbox = im.getbbox()
        if bbox:
            im = im.crop(bbox)
        scale = min(box / max(1, im.width), box / max(1, im.height))
        nw = max(1, int(round(im.width * scale)))
        nh = max(1, int(round(im.height * scale)))
        resized = im.resize((nw, nh), resample)
        canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        canvas.alpha_composite(resized, ((size - nw) // 2, (size - nh) // 2))
        canvas.save(dest_path, "PNG")


def run_generation(
    kit_id: str,
    *,
    only: list[str] | None = None,
    seed: int = 9901,
    tier: str = "pbr20",
    job_id: str = "",
    summary_out: Path | None = None,
) -> dict[str, Any]:
    kit = ui_kit.get_ui_kit(UI_KITS_ROOT, kit_id)
    if kit is None:
        raise FileNotFoundError(f"Unknown UI kit: {kit_id}")
    kdir = ui_kit.safe_kit_dir(UI_KITS_ROOT, kit_id)
    ds = kit["design_system"]
    icon_sz = int(ds.get("icons", {}).get("size", 128))

    prof_name = str(ds.get("textures", {}).get("icon_profile") or "custom_ui_icon.json")
    prof_path = (PROFILES_DIR / prof_name).resolve()
    if not prof_path.is_file():
        prof_path = (PROFILES_DIR / "custom_ui_icon.json").resolve()
    if not prof_path.is_file():
        prof_path = (PROFILES_DIR / "hd2d_monster_sprite.json").resolve()
    prof_data = json.loads(prof_path.read_text(encoding="utf-8"))
    is_pixel_crisp = (ds.get("geometry_style") == "pixel_crisp") or (int(prof_data.get("pixelArtGrid", 0)) > 0)
    icon_style_hint = str(ds.get("icons", {}).get("style") or "").strip()

    only_set = {x.strip() for x in (only or []) if x.strip()}
    icon_comps = [c for c in kit["components"] if c["kind"] == "icon" and (not only_set or c["id"] in only_set)]
    want_surface = bool(kit.get("surface_texture_prompt")) and (not only_set or "tex_surface_bg" in only_set)

    if not icon_comps and not want_surface:
        kit["status"] = "ready"
        ui_kit.run_ui_kit_qa(kdir, kit)
        return ui_kit.save_ui_kit_raw(UI_KITS_ROOT, kit)

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    eff_job_id = job_id.strip() or f"{ts}_uikit_{kit['id']}"
    jdir = (JOBS_ROOT / eff_job_id).resolve()
    jdir.mkdir(parents=True, exist_ok=True)

    no_lightning = tier != "lightning8"
    steps = 20 if no_lightning else 8
    cfg = 3.5 if no_lightning else 1.0
    easycache = 0.15 if no_lightning else 0.0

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
    d_icon = style_guide.compile_style_directives(proj, asset_category="ui_icon", roots=sg_roots)
    d_surf = style_guide.compile_style_directives(proj, asset_category="ui_surface", roots=sg_roots)
    sg_obj = (proj or {}).get("style_guide") or {}
    override_icon_prof = bool(d_icon["active"] and (sg_obj.get("art_direction") or sg_obj.get("shading_style", "auto") != "auto"))

    stills: list[dict[str, Any]] = []
    for idx, comp in enumerate(icon_comps):
        raw_p = str(comp.get("prompt") or comp.get("name") or comp["id"]).strip()
        eff_p = (
            f"{icon_style_hint}, {raw_p}"
            if (prof_path.name == "custom_ui_icon.json" and icon_style_hint and icon_style_hint.lower() not in raw_p.lower())
            else raw_p
        )
        icon_neg = "text, watermark, UI card border, frame, cropped icon, multiple objects, blurry"
        eff_p, icon_neg = style_guide.inject_style_into_prompt(
            f"single centered 2D game UI inventory icon isolated cleanly on uniform solid #1B1E24 dark neutral matte background, {eff_p}",
            icon_neg,
            d_icon,
            using_style_refs=False,
        )
        icon_item: dict[str, Any] = {
            "name": comp["id"],
            "out": str(jdir),
            "seed": seed + idx * 101,
            "prompt": eff_p,
        }
        if override_icon_prof:
            icon_item["rawPrompt"] = True
            icon_item["negative"] = icon_neg
        elif d_icon.get("negative_append"):
            icon_item["negative"] = icon_neg
        if int((d_icon.get("outline_ops") or {}).get("outline_px") or 0) > 0:
            icon_item["outlineOps"] = d_icon["outline_ops"]
        if d_icon.get("palette_lock_ops"):
            icon_item["paletteLockOps"] = d_icon["palette_lock_ops"]
        if d_icon.get("style_lora"):
            icon_item["styleLora"] = d_icon["style_lora"]
        stills.append(icon_item)
    if want_surface:
        surf_p, surf_n = style_guide.inject_style_into_prompt(
            str(kit["surface_texture_prompt"]),
            "border, frame, UI, panel edge, text, watermark, object, logo",
            d_surf,
            using_style_refs=False,
        )
        stills.append({
            "name": "tex_surface_bg",
            "out": str(jdir),
            "seed": seed + 7001,
            "prompt": surf_p,
            "rawPrompt": True,
            "cutout": "none",
            "negative": surf_n,
        })

    manifest = {
        "uiKitId": kit["id"],
        "projectId": kit.get("project_id"),
        "defaults": {
            "profile": str(prof_path),
            "quant": str(prof_data.get("quant", "nvfp4")),
            "clipDevice": "default",
            "noLightning": no_lightning,
            "steps": steps,
            "cfg": cfg,
            "easyCache": easycache,
            "width": int(prof_data.get("width", 768)),
            "height": int(prof_data.get("height", 768)),
            "cutout": str(prof_data.get("cutout", "birefnet")),
            "exportSize": int(prof_data.get("exportSize", 256)),
            "padMargin": int(prof_data.get("padMargin", 18)),
            "pixelArtGrid": int(prof_data.get("pixelArtGrid", 0)),
        },
        "stills": stills,
    }
    manifest_path = jdir / "manifest.json"
    batch_summary_path = summary_out or (jdir / "batch_summary.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"[UIKit] Generating {len(stills)} texture/icon item(s) for {kit['id']} via {prof_path.name} ({tier})...", flush=True)
    t0 = time.perf_counter()
    _run_studio_batch([
        str(manifest_path),
        "--two-phase-cond",
        "--batch-size",
        "4" if no_lightning else "2",
        "--auto-reroll",
        "1",
        "--summary-out",
        str(batch_summary_path),
    ])
    total_wall = round(time.perf_counter() - t0, 2)

    summary = json.loads(batch_summary_path.read_text(encoding="utf-8"))
    by_name = {str(rec.get("name")): rec for rec in summary.get("stills", [])}

    for comp in kit["components"]:
        cid = comp["id"]
        if cid in by_name and comp["kind"] == "icon":
            rec = by_name[cid]
            src_str = rec.get("cutout_png") or rec.get("raw_png")
            if src_str and Path(src_str).is_file():
                _fit_rgba_icon(Path(src_str), kdir / comp["file"], icon_sz, pixel_crisp=is_pixel_crisp)
                comp["status"] = "ready"
                comp["seed"] = rec.get("seed")

    surf_rec = by_name.get("tex_surface_bg")
    surf_src_str = (surf_rec.get("processed_png") or surf_rec.get("cutout_png") or surf_rec.get("raw_png")) if surf_rec else None
    if surf_src_str and Path(surf_src_str).is_file():
        surf_dest = kdir / "assets" / "surface" / "tex_surface_bg.png"
        surf_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(surf_src_str, surf_dest)
        kit["surface_texture"] = "assets/surface/tex_surface_bg.png"
        ui_kit.render_structural_components(kdir, ds, surface_texture_path=surf_dest)

    kit["status"] = "ready"
    gen_jobs = list(kit.get("generation_jobs") or [])
    if eff_job_id not in gen_jobs:
        gen_jobs.append(eff_job_id)
    kit["generation_jobs"] = gen_jobs
    kit["gpu_timings"] = {
        "job_id": eff_job_id,
        "tier": tier,
        "profile": prof_path.name,
        "wall_total_s": summary.get("wall_total_s", total_wall),
        "stills_encode_s": summary.get("stills_encode_s"),
        "stills_avg_s": summary.get("stills_avg_s"),
        "items_count": len(stills),
        "reroll_count": summary.get("reroll_count", 0),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    ui_kit.run_ui_kit_qa(kdir, kit)
    updated = ui_kit.save_ui_kit_raw(UI_KITS_ROOT, kit)
    print(f"[UIKit] Complete for {kit['id']} in {kit['gpu_timings']['wall_total_s']}s", flush=True)
    return updated


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate GPU UI-kit icons and surface textures")
    ap.add_argument("kit_id")
    ap.add_argument("--only", default="", help="Comma-separated component IDs to regenerate")
    ap.add_argument("--seed", type=int, default=9901)
    ap.add_argument("--tier", choices=["pbr20", "lightning8"], default="pbr20")
    ap.add_argument("--job-id", default="")
    ap.add_argument("--summary-out", type=Path, default=None)
    args = ap.parse_args()

    only_list = [x.strip() for x in args.only.split(",") if x.strip()] if args.only else None
    run_generation(
        args.kit_id,
        only=only_list,
        seed=args.seed,
        tier=args.tier,
        job_id=args.job_id,
        summary_out=args.summary_out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
