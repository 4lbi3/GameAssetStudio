#!/usr/bin/env python3
"""Generate or update World Kit tiles, autotile atlas, props, and backdrop via local GPU."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import inspect
import json
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from scripts import studio as studio_cli  # noqa: E402
from studio_runtime import birefnet_cutout, projects, style_guide, world_kit  # noqa: E402

OUTPUT_ROOT = STUDIO_ROOT / "output"
PROJECTS_ROOT = OUTPUT_ROOT / "projects"
WORLDS_ROOT = OUTPUT_ROOT / "world_kits"
JOBS_ROOT = OUTPUT_ROOT / "studio_jobs"
CHARACTERS_ROOT = OUTPUT_ROOT / "characters"
UI_KITS_ROOT = OUTPUT_ROOT / "ui_kits"
VFX_ROOT = OUTPUT_ROOT / "vfx_kits"
DIR_KITS_ROOT = OUTPUT_ROOT / "directional_characters"
PROFILES_DIR = STUDIO_ROOT / "profiles"
STUDIO_PY = STUDIO_ROOT / "scripts" / "studio.py"


def _run_studio_batch(cli_args: list[str]) -> None:
    rc = studio_cli.main(["batch", *cli_args])
    sys.stdout.flush()
    if rc != 0:
        raise RuntimeError(f"studio batch failed with exit code {rc}")


_PROP_SCALE_RATIOS: dict[str, float] = {
    "small": 0.56,
    "medium": 0.84,
    "large": 0.92,
    "monument": 0.95,
}

_WORLD_ONLY_ALIASES: dict[str, str] = {
    "primary": "tile_primary",
    "primary_terrain": "tile_primary",
    "grass": "tile_primary",
    "floor": "tile_primary",
    "ground": "tile_primary",
    "secondary": "tile_secondary",
    "secondary_terrain": "tile_secondary",
    "cobble": "tile_secondary",
    "cobblestone": "tile_secondary",
    "path": "tile_secondary",
    "wall": "tile_secondary",
    "walls": "tile_secondary",
    "wall_elevation": "tile_secondary",
    "backdrop": "backdrop_parallax",
    "parallax": "backdrop_parallax",
    "autotile": "atlas_autotile",
}

_WALL_ELEVATION_RE = re.compile(
    r"\b(?:walls?|wainscot(?:ing)?|brickwork|masonry|wallpaper|facade|elevation)\b",
    re.IGNORECASE,
)


def _is_wall_elevation_prompt(prompt: str) -> bool:
    return bool(_WALL_ELEVATION_RE.search(str(prompt or "")))


def _expand_world_only_aliases(only: list[str] | None, kit: dict[str, Any] | None = None) -> set[str]:
    comp_ids = {str(c.get("id") or "").strip() for c in (kit or {}).get("components", []) if str(c.get("id") or "").strip()}
    out: set[str] = set()
    for raw in only or []:
        tok = str(raw or "").strip()
        if not tok:
            continue
        out.add(tok)
        low = tok.lower()
        for cid in comp_ids:
            if cid.lower() == low:
                out.add(cid)
        if low in _WORLD_ONLY_ALIASES and low not in comp_ids:
            out.add(_WORLD_ONLY_ALIASES[low])
    return out


def _tile_prompt_pair(
    base_prefix: str,
    terrain_prompt: str,
    base_neg: str,
    *,
    px_hint: str = "",
) -> tuple[str, str]:
    if _is_wall_elevation_prompt(terrain_prompt):
        wall_prefix = (
            f"{px_hint}straight-on 90-degree front orthographic interior wall elevation tileable horizontally "
            "edge-to-edge (upper trim/beam at top, dado/wainscoting or base trim along bottom), flat even front lighting"
        )
        neg_parts = [p.strip() for p in str(base_neg or "").split(",") if p.strip() and p.strip().lower() not in {"wall", "walls"}]
        return wall_prefix, ", ".join(neg_parts)
    return base_prefix, base_neg


def _infer_prop_scale_class(comp: dict[str, Any]) -> str:
    explicit = str(comp.get("scale_class") or "").strip().lower()
    if explicit in _PROP_SCALE_RATIOS:
        return explicit
    txt = f"{comp.get('shape', '')} {comp.get('id', '')} {comp.get('name', '')}".lower()
    if any(k in txt for k in ("obelisk", "monolith", "statue", "arch", "pillar", "shrine", "tower", "tree", "oak", "pine", "boulder", "large", "huge", "giant")):
        return "large"
    if any(k in txt for k in ("torch", "lantern", "candle", "mushroom", "jar", "bottle", "crystal", "sign")):
        return "small"
    return "medium"


def _fit_prop_rgba(
    src_path: Path,
    dest_path: Path,
    size: int = 256,
    *,
    pixel_crisp: bool = False,
    scale_class: str = "medium",
    add_contact_ao: bool = True,
) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    pad = max(8, round(size * 0.06))
    ratio = _PROP_SCALE_RATIOS.get(str(scale_class or "medium").lower(), 0.84)
    box = max(16, int(round((size - pad * 2) * ratio)))
    with Image.open(src_path) as raw:
        im = raw.convert("RGBA")
        bbox = im.getbbox()
        if bbox:
            im = im.crop(bbox)
        scale = min(box / max(1, im.width), box / max(1, im.height))
        nw = max(1, int(round(im.width * scale)))
        nh = max(1, int(round(im.height * scale)))
        if pixel_crisp:
            resized = im.resize((nw, nh), Image.Resampling.NEAREST)
        else:
            c_arr = np.asarray(im, dtype=np.uint8)
            rs_rgb, rs_a = birefnet_cutout.resize_premultiplied_rgba(c_arr[:, :, :3], c_arr[:, :, 3], (nw, nh))
            resized = Image.fromarray(np.dstack([rs_rgb, rs_a]), mode="RGBA")
        canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        ox = (size - nw) // 2
        oy = max(pad, size - pad - nh)
        if add_contact_ao and not pixel_crisp:
            ao_im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
            ao_w = max(8, int(round(nw * 0.64)))
            ao_h = max(4, int(round(max(6, nh * 0.14))))
            ax0 = (size - ao_w) // 2
            ay0 = min(size - ao_h - 1, max(0, oy + nh - ao_h // 2))
            ImageDraw.Draw(ao_im).ellipse((ax0, ay0, ax0 + ao_w, ay0 + ao_h), fill=(8, 10, 14, 72))
            canvas.alpha_composite(ao_im)
        canvas.alpha_composite(resized, (ox, oy))
        canvas.save(dest_path, "PNG")


def run_generation(
    kit_id: str,
    *,
    only: list[str] | None = None,
    seed: int = 12101,
    tier: str = "pbr20",
    job_id: str = "",
    summary_out: Path | None = None,
) -> dict[str, Any]:
    kit = world_kit.get_world_kit(WORLDS_ROOT, kit_id)
    if kit is None:
        raise FileNotFoundError(f"Unknown world kit: {kit_id}")
    kdir = world_kit.safe_world_dir(WORLDS_ROOT, kit_id)
    ts_px = int(kit["tile_size"])
    is_px = bool(kit.get("pixel_crisp", False))
    persp = str(kit.get("perspective") or "top_down").replace("_", "-")

    only_set = _expand_world_only_aliases(only, kit)
    tile_prof = (PROFILES_DIR / "world_tile_texture.json").resolve()
    prop_prof = (PROFILES_DIR / "world_prop_sprite.json").resolve()
    tile_prof_data = json.loads(tile_prof.read_text(encoding="utf-8"))

    ts_utc = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    eff_job_id = job_id.strip() or f"{ts_utc}_world_{kit['id']}"
    jdir = (JOBS_ROOT / eff_job_id).resolve()
    jdir.mkdir(parents=True, exist_ok=True)

    no_lightning = tier != "lightning8"
    steps = 20 if no_lightning else 8
    cfg = 3.5 if no_lightning else 1.0
    easycache = 0.15 if no_lightning else 0.0

    px_hint = (
        "16-bit SNES RPG pixel art uniform surface texture, crisp unblurred pixels, "
        if is_px
        else ""
    )
    raw_persp = str(kit.get("perspective") or "top_down").strip().lower()
    if raw_persp == "side_scroller":
        t_p_prefix = f"{px_hint}straight-on 90-degree side-scroller 2D platformer solid underground rock or earth block cross-section texture, seamless repeating edge-to-edge fill, flat even front lighting"
        t_s_prefix = f"{px_hint}straight-on 90-degree side-scroller 2D platformer horizontal ground surface ledge crust or mossy overhang texture, seamless repeating left-to-right"
        t_neg = "top-down floor view, aerial map, horizon, sky, border, frame, walls, stairs, characters, isolated object, vignette, text, watermark"
    elif raw_persp == "isometric":
        t_p_prefix = f"{px_hint}strictly flat 90-degree orthographic seamless tileable edge-to-edge repeating ground surface texture, uniform diffuse overhead lighting"
        t_s_prefix = t_p_prefix
        t_neg = "border, frame, walls, stairs, steps, pillars, columns, ruins, buildings, arches, 3D vertical spikes, horizon, sky, perspective vanishing point, characters, isolated object on blank background, vignette, text, watermark"
    else:
        t_p_prefix = f"{px_hint}strictly flat 90-degree orthographic top-down seamless tileable edge-to-edge repeating ground surface texture, uniform overhead lighting"
        t_s_prefix = t_p_prefix
        t_neg = "border, frame, walls, stairs, steps, pillars, columns, ruins, buildings, arches, 3D objects, horizon, sky, perspective vanishing point, characters, isolated object on blank background, vignette, text, watermark"
    if is_px:
        t_neg = (
            f"{t_neg}, high-frequency RGB noise, TV static, film grain, tiny uniform repeating pebble grid, "
            "waffle grid, repeating square patches, tiled yellow blocks, obvious grid seams, "
            "8x8 dot stamp pattern, diamond pattern, checkerboard, road border, big boulders, stones in a row, grid of tiles"
        )
    stills: list[dict[str, Any]] = []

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
    _comp_params = inspect.signature(style_guide.compile_style_directives).parameters
    _persp_kw = {"perspective": raw_persp} if "perspective" in _comp_params else {}
    d_tile = style_guide.compile_style_directives(proj, asset_category="world_tile", roots=sg_roots, **_persp_kw)
    d_bg = style_guide.compile_style_directives(proj, asset_category="world_backdrop", roots=sg_roots, **_persp_kw)
    d_prop = style_guide.compile_style_directives(proj, asset_category="world_prop", roots=sg_roots, **_persp_kw)
    sg_obj = (proj or {}).get("style_guide") or {}
    override_prop_prof = bool(d_prop["active"] and (sg_obj.get("art_direction") or sg_obj.get("shading_style", "auto") != "auto"))

    if not only_set or "tile_primary" in only_set or "atlas_autotile" in only_set:
        p_pref, p_neg_base = _tile_prompt_pair(t_p_prefix, kit["primary_terrain_prompt"], t_neg, px_hint=px_hint)
        tp_p, tp_n = style_guide.inject_style_into_prompt(
            f"{p_pref}, {kit['primary_terrain_prompt']}",
            p_neg_base,
            d_tile,
            using_style_refs=False,
        )
        t1_item: dict[str, Any] = {
            "name": "tile_primary",
            "profile": str(tile_prof),
            "out": str(jdir),
            "seed": seed,
            "rawPrompt": True,
            "cutout": "none",
            "pixelArt": 64 if is_px else 0,
            "prompt": tp_p,
        }
        if tp_n:
            t1_item["negative"] = tp_n
        stills.append(t1_item)
    if not only_set or "tile_secondary" in only_set or "atlas_autotile" in only_set:
        s_pref, s_neg_base = _tile_prompt_pair(t_s_prefix, kit["secondary_terrain_prompt"], t_neg, px_hint=px_hint)
        ts_p, ts_n = style_guide.inject_style_into_prompt(
            f"{s_pref}, {kit['secondary_terrain_prompt']}",
            s_neg_base,
            d_tile,
            using_style_refs=False,
        )
        t2_item: dict[str, Any] = {
            "name": "tile_secondary",
            "profile": str(tile_prof),
            "out": str(jdir),
            "seed": seed + 101,
            "rawPrompt": True,
            "cutout": "none",
            "pixelArt": 64 if is_px else 0,
            "prompt": ts_p,
        }
        if ts_n:
            t2_item["negative"] = ts_n
        stills.append(t2_item)
    if kit.get("backdrop_prompt") and (not only_set or "backdrop_parallax" in only_set):
        bg_p, bg_n = style_guide.inject_style_into_prompt(
            f"{px_hint}wide horizontal parallax game environment backdrop horizon, {kit['backdrop_prompt']}, zero frame, zero UI, zero text",
            "border, frame, UI, characters, close-up grid, text, watermark",
            d_bg,
            using_style_refs=False,
        )
        stills.append({
            "name": "backdrop_parallax",
            "profile": str(tile_prof),
            "out": str(jdir),
            "seed": seed + 303,
            "width": 1024,
            "height": 512,
            "rawPrompt": True,
            "cutout": "none",
            "pixelArt": 0,
            "prompt": bg_p,
            "negative": bg_n,
        })
    if raw_persp == "top_down":
        prop_cam_hint = "strict 3/4 top-down 16-bit RPG overworld camera angle (consistent 45-degree overhead game sprite view, NOT isometric 3D cube, NOT flat side-scroller)"
        prop_cam_neg = ", isometric cube, floating square turf block, diorama tile slab, side-view platformer perspective"
    elif raw_persp == "isometric":
        prop_cam_hint = "strict 2:1 isometric game camera angle"
        prop_cam_neg = ", side-view platformer perspective, flat 90-degree overhead"
    else:
        prop_cam_hint = "strict straight-on 90-degree 2D side-scroller camera angle"
        prop_cam_neg = ", isometric cube, top-down aerial view"

    for idx, comp in enumerate(c for c in kit["components"] if c["kind"] == "prop"):
        if only_set and comp["id"] not in only_set:
            continue
        prop_refs = d_prop.get("reference_paths") or []
        use_prop_refs = bool(d_prop["active"] and prop_refs)
        pr_base = f"{comp['prompt']}, {px_hint}{prop_cam_hint}, isolated single 2D game prop on clean uniform solid #1B1E24 dark neutral matte background, zero ground plane, zero cast shadow"
        pr_neg_base = f"blurry, text, watermark, ground plane, cast shadow, busy background, character body, cropped edge{prop_cam_neg}"
        pr_p, pr_n = style_guide.inject_style_into_prompt(
            pr_base,
            pr_neg_base,
            d_prop,
            using_style_refs=use_prop_refs,
        )
        prop_item: dict[str, Any] = {
            "name": comp["id"],
            "profile": str(prop_prof),
            "out": str(jdir),
            "seed": seed + 505 + idx * 101,
            "cutout": "birefnet",
            "pixelArt": 64 if is_px else 0,
            "prompt": pr_p,
        }
        if override_prop_prof or use_prop_refs:
            prop_item["rawPrompt"] = True
            prop_item["negative"] = pr_n
        elif d_prop.get("negative_append"):
            prop_item["negative"] = pr_n
        if use_prop_refs:
            prop_item["mode"] = "style"
            prop_item["quant"] = "q6" if no_lightning else "q4"
            prop_item["steps"] = steps
            prop_item["cfg"] = cfg
            prop_item["noLightning"] = no_lightning
            prop_item["easyCache"] = easycache
            for ridx, rp in enumerate(prop_refs[:3], start=1):
                prop_item[f"ref{ridx}"] = str(rp)
        line_style = str(sg_obj.get("line_style") or "").strip().lower()
        if int((d_prop.get("outline_ops") or {}).get("outline_px") or 0) > 0 and (is_px or line_style in ("pixel_outline", "ink_bold")):
            prop_item["outlineOps"] = d_prop["outline_ops"]
        if d_prop.get("palette_lock_ops"):
            prop_item["paletteLockOps"] = d_prop["palette_lock_ops"]
        if d_prop.get("style_lora"):
            prop_item["styleLora"] = d_prop["style_lora"]
        stills.append(prop_item)

    if not stills:
        raise ValueError("No matching world kit targets to generate")

    manifest = {
        "worldKitId": kit["id"],
        "projectId": kit.get("project_id"),
        "defaults": {
            "profile": str(tile_prof),
            "quant": str(tile_prof_data.get("quant", "nvfp4")),
            "clipDevice": "default",
            "noLightning": no_lightning,
            "steps": steps,
            "cfg": cfg,
            "easyCache": easycache,
            "width": int(tile_prof_data.get("width", 768)),
            "height": int(tile_prof_data.get("height", 768)),
            "exportSize": 256,
            "padMargin": 16,
            "pixelArtGrid": 64 if is_px else 0,
        },
        "stills": stills,
    }
    manifest_path = jdir / "manifest.json"
    batch_summary_path = summary_out or (jdir / "batch_summary.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"[WorldKit] Generating {len(stills)} terrain/backdrop/prop item(s) for {kit['id']} ({tier})...", flush=True)
    t0 = time.perf_counter()
    _run_studio_batch([
        str(manifest_path),
        "--two-phase-cond",
        "--batch-size",
        "4",
        "--auto-reroll",
        "1",
        "--summary-out",
        str(batch_summary_path),
    ])
    total_wall = round(time.perf_counter() - t0, 2)
    summary = json.loads(batch_summary_path.read_text(encoding="utf-8"))
    by_name = {str(rec.get("name")): rec for rec in summary.get("stills", [])}

    p_path = kdir / "assets" / "tiles" / "tile_primary.png"
    s_path = kdir / "assets" / "tiles" / "tile_secondary.png"

    if "tile_primary" in by_name and Path(by_name["tile_primary"]["raw_png"]).is_file():
        with Image.open(by_name["tile_primary"]["raw_png"]) as raw_p:
            wrap_y_p = not _is_wall_elevation_prompt(str(kit.get("primary_terrain_prompt") or ""))
            seam_p = world_kit.make_seamless_tile(raw_p, ts_px, pixel_crisp=is_px, wrap_y=wrap_y_p)
            seam_p.save(p_path, "PNG")
    if "tile_secondary" in by_name and Path(by_name["tile_secondary"]["raw_png"]).is_file():
        with Image.open(by_name["tile_secondary"]["raw_png"]) as raw_s:
            wrap_y_s = not _is_wall_elevation_prompt(str(kit.get("secondary_terrain_prompt") or ""))
            seam_s = world_kit.make_seamless_tile(raw_s, ts_px, pixel_crisp=is_px, wrap_y=wrap_y_s)
            seam_s.save(s_path, "PNG")

    if p_path.is_file() and s_path.is_file():
        persp_mode = str(kit.get("perspective") or "top_down").strip().lower()
        with Image.open(p_path) as pim, Image.open(s_path) as sim:
            atlas, var_a, var_b = world_kit.build_autotile_atlas(pim, sim, ts_px, pixel_crisp=is_px)
            blob_atlas = world_kit.build_blob_autotile_atlas(
                pim, sim, ts_px, perspective=persp_mode, pixel_crisp=is_px
            )
            atlas.save(kdir / "assets" / "tiles" / "atlas_autotile.png", "PNG")
            blob_atlas.save(kdir / "assets" / "tiles" / "atlas_blob.png", "PNG")
            var_a.save(kdir / "assets" / "tiles" / "tile_variant_a.png", "PNG")
            var_b.save(kdir / "assets" / "tiles" / "tile_variant_b.png", "PNG")
            kit["blob_atlas_file"] = "assets/tiles/atlas_blob.png"
            if persp_mode == "isometric":
                iso_atlas = world_kit.build_isometric_tile_atlas(pim, sim, ts_px, pixel_crisp=is_px)
                iso_atlas.save(kdir / "assets" / "tiles" / "atlas_iso.png", "PNG")
                kit["iso_atlas_file"] = "assets/tiles/atlas_iso.png"

    if "backdrop_parallax" in by_name and Path(by_name["backdrop_parallax"]["raw_png"]).is_file():
        bd_dest = kdir / "assets" / "backdrop" / "backdrop_parallax.png"
        bd_dest.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(by_name["backdrop_parallax"]["raw_png"]) as raw_bd:
            world_kit.make_horizontal_seamless_backdrop(raw_bd, pixel_crisp=is_px).save(bd_dest, "PNG")

    for comp in kit["components"]:
        cid = comp["id"]
        if comp["kind"] == "prop" and cid in by_name:
            rec = by_name[cid]
            src_str = rec.get("cutout_png") or rec.get("raw_png")
            if src_str and Path(src_str).is_file():
                _fit_prop_rgba(
                    Path(src_str),
                    kdir / comp["file"],
                    size=256,
                    pixel_crisp=is_px,
                    scale_class=_infer_prop_scale_class(comp),
                    add_contact_ao=(not is_px),
                )
        if cid in by_name or (comp["kind"] == "atlas" and ("tile_primary" in by_name or "tile_secondary" in by_name)):
            shutil.rmtree(kdir / "_materials" / f"world_component__{cid}", ignore_errors=True)
        comp["status"] = "ready"

    kit["status"] = "ready"
    gen_jobs = list(kit.get("generation_jobs") or [])
    if eff_job_id not in gen_jobs:
        gen_jobs.append(eff_job_id)
    kit["generation_jobs"] = gen_jobs
    kit["gpu_timings"] = {
        "job_id": eff_job_id,
        "tier": tier,
        "wall_total_s": summary.get("wall_total_s", total_wall),
        "stills_encode_s": summary.get("stills_encode_s"),
        "stills_avg_s": summary.get("stills_avg_s"),
        "items_count": len(stills),
        "reroll_count": summary.get("reroll_count", 0),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    world_kit.run_world_kit_qa(kdir, kit)
    updated = world_kit.save_world_kit_raw(WORLDS_ROOT, kit)
    print(f"[WorldKit] Complete for {kit['id']} in {kit['gpu_timings']['wall_total_s']}s", flush=True)
    return updated


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate GPU world kit tiles, props & backdrops")
    ap.add_argument("kit_id")
    ap.add_argument("--only", default="")
    ap.add_argument("--seed", type=int, default=12101)
    ap.add_argument("--tier", choices=["pbr20", "lightning8"], default="pbr20")
    ap.add_argument("--job-id", default="")
    ap.add_argument("--summary-out", type=Path, default=None)
    args = ap.parse_args()
    only_list = [x.strip() for x in args.only.split(",") if x.strip()] if args.only else None
    run_generation(args.kit_id, only=only_list, seed=args.seed, tier=args.tier, job_id=args.job_id, summary_out=args.summary_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
