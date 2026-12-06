#!/usr/bin/env python3
"""GPU Modular Paperdoll & Swappable AI Equipment Generator (`Qwen-Image` / `Qwen-Edit` + `BiRefNet` + Style Bible)."""

from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

from PIL import Image

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from scripts import studio as studio_cli  # noqa: E402
from studio_runtime import (  # noqa: E402
    animation_rig,
    modular_character,
    projects,
    style_guide,
)

OUTPUT_ROOT = STUDIO_ROOT / "output"
PROJECTS_ROOT = OUTPUT_ROOT / "projects"
JOBS_ROOT = OUTPUT_ROOT / "studio_jobs"
MODULAR_CHARS_ROOT = OUTPUT_ROOT / "modular_characters"
ANIMATION_RIGS_ROOT = OUTPUT_ROOT / "animation_rigs"
CHARS_ROOT = OUTPUT_ROOT / "characters"
WORLDS_ROOT = OUTPUT_ROOT / "world_kits"
VFX_ROOT = OUTPUT_ROOT / "vfx_kits"
UI_KITS_ROOT = OUTPUT_ROOT / "ui_kits"
DIR_KITS_ROOT = OUTPUT_ROOT / "directional_characters"

_SLOT_GUIDANCE = {
    "weapon": "isolated single handheld 2D game weapon icon/sprite angled cleanly upright with grip visible, zero hands, zero character body",
    "shield": "isolated single 2D game heraldic shield front-3/4 view, clean silhouette, zero arms or body",
    "helmet": "isolated 2D game headgear/helmet facing right side profile, empty interior neck opening, zero face or body",
    "armor": "isolated 2D game cuirass/chestplate armor torso piece without head, arms, or legs",
    "cape_back": "isolated flowing 2D game cloak/cape silhouette draped cleanly from collar, zero character body",
    "head": "isolated 2D game character head portrait facing right side profile, crisp silhouette",
    "torso": "isolated 2D game character tunic/torso garment without limbs or head",
    "front_arm": "isolated 2D game armored front gauntlet/arm pointing downward, crisp edges",
    "back_arm": "isolated 2D game armored off-hand vambrace/arm pointing downward, crisp edges",
    "front_leg": "isolated 2D game armored front greave & boot pointing downward",
    "back_leg": "isolated 2D game armored back greave & boot pointing downward",
    "saddle_armor": "isolated 2D game mount barding/saddle piece, clean profile, zero mount body",
}


def _write_modular_summary_outputs(
    out_payload: dict[str, Any],
    jdir: Path,
    summary_path: Path,
    args_summary_out: str,
) -> None:
    """Persist modular summary without clobbering studio batch_summary.json."""
    mod_sum_path = jdir / "modular_generation_summary.json"
    mod_sum_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    if not args_summary_out:
        return
    target = Path(args_summary_out)
    if summary_path.is_file() and target.resolve() == summary_path.resolve():
        try:
            existing_batch = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            existing_batch = {}
        if isinstance(existing_batch, dict):
            existing_batch["modular_result"] = out_payload
            target.write_text(json.dumps(existing_batch, indent=2), encoding="utf-8")
            return
    target.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")


def build_modular_part_prompt(
    slot: str,
    item_prompt: str,
    *,
    style_dna: str = "",
    character_name: str = "",
) -> tuple[str, str]:
    """Build isolated studio-matte prompt & negative prompt for generating a single swappable modular equipment part."""
    s_clean = modular_character.validate_safe_id(slot or "weapon", "slot").lower()
    desc = str(item_prompt or "").strip() or f"ornate fantasy {s_clean.replace('_', ' ')}"
    slot_hint = _SLOT_GUIDANCE.get(s_clean, f"isolated modular 2D game {s_clean.replace('_', ' ')} equipment sprite")
    char_ctx = f"matching the armor palette and scale of {character_name}, " if str(character_name or "").strip() else ""
    style_ctx = f"{style_dna.strip()}, " if str(style_dna or "").strip() else "crisp hand-painted 2D HD RPG game art, "

    pos = (
        f"Exact style match, {style_ctx}{char_ctx}{desc}, {slot_hint}, "
        "centered object with generous padding on a uniform solid #1B1E24 dark neutral matte background, "
        "no drop shadow, no floor, no text, clean painted silhouette"
    )
    neg = (
        "full character body, holding hand, mannequin, multiple items, duplicate object, collage, split frame, "
        "drop shadow, ground shadow, checkerboard, watermark, text, blurry"
    )
    return pos, neg


def build_modular_paperdoll_prompt(
    character_prompt: str,
    *,
    style_dna: str = "",
    rig_id: str = "humanoid_standard",
) -> tuple[str, str]:
    """Build neutral rest-stance prompt for generating a base paperdoll character ready for geodesic mesh rigging."""
    desc = str(character_prompt or "").strip() or "armored agile knight warrior with tunic and boots"
    style_ctx = f"{style_dna.strip()}, " if str(style_dna or "").strip() else "crisp hand-painted 2D HD RPG character sprite, "
    stance_note = (
        "facing strictly right in clear readable neutral idle combat stance, "
        "arms slightly separated from torso silhouette so limbs can articulate cleanly, legs shoulder-width apart, feet grounded"
        if "humanoid" in str(rig_id or "").lower()
        else "clean neutral profile stance, separated readable limbs, clear silhouette"
    )
    pos = (
        f"{style_ctx}{desc}, full-body 2D game sprite, {stance_note}, "
        "uniform solid #1B1E24 dark neutral matte background, no floor shadow, no text, single character only"
    )
    neg = (
        "multiple views, character sheet, collage, cropped head, cropped boots, dynamic action blur, "
        "ground shadow, drop shadow, pedestal, checkerboard, watermark, text"
    )
    return pos, neg


def _run_studio_batch(cli_args: list[str]) -> None:
    rc = studio_cli.main(["batch", *cli_args])
    sys.stdout.flush()
    if rc != 0:
        raise RuntimeError(f"studio batch failed with exit code {rc}")


def _write_matte_ref_canvas(out_path: Path, src_sprite: Path | None = None, *, size: int = 768) -> None:
    canvas = Image.new("RGBA", (size, size), (27, 30, 36, 255))
    if src_sprite and src_sprite.is_file():
        with Image.open(src_sprite) as im:
            spr = im.convert("RGBA")
        scale = min(int(size * 0.72) / max(1, spr.width), int(size * 0.72) / max(1, spr.height))
        nw = max(8, int(round(spr.width * scale)))
        nh = max(8, int(round(spr.height * scale)))
        resized = spr.resize((nw, nh), Image.Resampling.LANCZOS)
        canvas.alpha_composite(resized, ((size - nw) // 2, (size - nh) // 2))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_path, "PNG")


_write_magenta_ref_canvas = _write_matte_ref_canvas


def _png_b64_from_file(path: Path) -> str:
    with Image.open(path) as im:
        buf = io.BytesIO()
        im.convert("RGBA").save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate modular 2D paperdoll base or isolated AI equipment slot part.")
    parser.add_argument("--mode", choices=("part", "paperdoll"), default="part")
    parser.add_argument("--char-id", default="")
    parser.add_argument("--name", default="")
    parser.add_argument("--rig-id", default="humanoid_standard")
    parser.add_argument("--slot", default="weapon")
    parser.add_argument("--variant-id", default="")
    parser.add_argument("--label", default="")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--project-id", default="")
    parser.add_argument("--tier", choices=("fast8", "pbr20"), default="fast8")
    parser.add_argument("--cell-size", type=int, default=256)
    parser.add_argument("--pixel-crisp", action="store_true")
    parser.add_argument("--mod-root", default=str(MODULAR_CHARS_ROOT))
    parser.add_argument("--rigs-root", default=str(ANIMATION_RIGS_ROOT))
    parser.add_argument("--projects-root", default=str(PROJECTS_ROOT))
    parser.add_argument("--jobs-root", default=str(JOBS_ROOT))
    parser.add_argument("--comfy-url", default="")
    parser.add_argument("--seed", type=int, default=31401)
    parser.add_argument("--job-id", default="")
    parser.add_argument("--summary-out", default="")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    mod_root = Path(args.mod_root).resolve()
    rigs_root = Path(args.rigs_root).resolve()
    proj_root = Path(args.projects_root).resolve()
    jobs_root = Path(args.jobs_root).resolve()
    if args.comfy_url:
        os.environ["COMFYUI_URL"] = str(args.comfy_url).rstrip("/")

    pid = str(args.project_id or "").strip()
    proj = projects.get_project(proj_root, pid) if pid else None
    sg_roots = {
        "projects_root": proj_root,
        "jobs_root": jobs_root,
        "chars_root": CHARS_ROOT,
        "worlds_root": WORLDS_ROOT,
        "vfx_root": VFX_ROOT,
        "ui_kits_root": UI_KITS_ROOT,
        "dir_kits_root": DIR_KITS_ROOT,
    }
    style_dir = style_guide.compile_style_directives(proj, asset_category="character", roots=sg_roots)
    style_dna = str(style_dir.get("style_prefix") or "")

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    jid = str(args.job_id or f"{ts}_mod_{args.mode}").strip()
    jdir = (jobs_root / jid).resolve()
    jdir.mkdir(parents=True, exist_ok=True)
    is_pbr = (args.tier == "pbr20")

    if args.mode == "part":
        cid = modular_character.validate_safe_id(args.char_id, "char_id")
        ch = modular_character.get_modular_character(mod_root, cid)
        if ch is None:
            raise SystemExit(f"Unknown modular character: {cid}")
        if not pid and ch.get("project_id"):
            pid = str(ch["project_id"])
            proj = projects.get_project(proj_root, pid)
            style_dir = style_guide.compile_style_directives(proj, asset_category="character", roots=sg_roots)
            style_dna = str(style_dir.get("style_prefix") or "")

        slot = modular_character.validate_safe_id(args.slot, "slot")
        vid = modular_character.validate_safe_id(
            args.variant_id or modular_character.sanitize_slug(f"ai_{slot}_{int(time.time()) % 10000}"),
            "variant_id",
        )
        pos, neg = build_modular_part_prompt(
            slot,
            args.prompt,
            style_dna=style_dna,
            character_name=str(ch.get("name") or cid),
        )
        if style_dir.get("active"):
            pos, neg = style_guide.inject_style_into_prompt(pos, neg, style_dir, using_style_refs=False)

        cdir = modular_character.safe_mod_char_dir(mod_root, cid)
        hero_ref_cand = cdir / str(ch.get("skinned_hero_file") or "")
        use_edit = bool(ch.get("skinned_hero_file") and hero_ref_cand.is_file())

        manifest_path = jdir / "manifest.json"
        summary_path = jdir / "batch_summary.json"
        defaults: dict[str, Any] = {
            "quant": "q4",
            "clipDevice": "default",
            "noLightning": is_pbr,
            "steps": 20 if is_pbr else 8,
            "cfg": 3.5 if is_pbr else 1.0,
            "width": 768,
            "height": 768,
            "cutout": "birefnet",
            "exportSize": 384,
            "padMargin": 16,
            "negative": neg,
        }
        if style_dir.get("active") and style_dir.get("style_lora"):
            defaults["styleLora"] = style_dir["style_lora"]
        if style_dir.get("active") and style_dir.get("palette_lock_ops"):
            defaults["paletteLockOps"] = style_dir["palette_lock_ops"]

        if use_edit:
            ref_matte = jdir / "hero_ref_matte.png"
            _write_matte_ref_canvas(ref_matte, hero_ref_cand, size=768)
            defaults["mode"] = "style"
            iso_neg = "full body character, person, humanoid, head, face, arms, legs, torso, holding character"
            defaults["negative"] = f"{neg}, {iso_neg}" if neg else iso_neg
            slot_label = slot.replace("_", " ")
            iso_pos = (
                f"isolated standalone {slot_label} equipment item ONLY — remove the entire character body, head, face, torso, arms, and legs completely; "
                f"copy ONLY the art style, color palette, and shading from image1: {pos}"
            )
            manifest = {
                "modularCharId": cid,
                "projectId": pid or None,
                "defaults": defaults,
                "fusions": [{
                    "name": f"{cid}_{slot}_{vid}",
                    "out": str(jdir),
                    "seed": int(args.seed),
                    "ref1": str(ref_matte),
                    "heroRef": str(hero_ref_cand),
                    "prompt": iso_pos,
                }],
            }
        else:
            manifest = {
                "modularCharId": cid,
                "projectId": pid or None,
                "defaults": defaults,
                "stills": [{
                    "name": f"{cid}_{slot}_{vid}",
                    "out": str(jdir),
                    "seed": int(args.seed),
                    "prompt": pos,
                }],
            }

        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if args.dry_run:
            out_payload = {"ok": True, "dry_run": True, "mode": "part", "manifest": manifest}
            if args.summary_out:
                Path(args.summary_out).write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
            print(json.dumps(out_payload, indent=2))
            return 0

        _run_studio_batch([str(manifest_path), "--two-phase-cond", "--summary-out", str(summary_path)])
        batch_sum = json.loads(summary_path.read_text(encoding="utf-8"))
        rows = batch_sum.get("fusions") or batch_sum.get("stills") or []
        if not rows:
            raise RuntimeError("studio batch produced no modular part output")
        cut_str = rows[0].get("cutout_png") or rows[0].get("raw_png")
        if not cut_str or not Path(cut_str).is_file():
            raise RuntimeError("Generated part cutout PNG missing")

        roots_map = {
            "jobs_root": jobs_root,
            "worlds_root": WORLDS_ROOT,
            "vfx_root": VFX_ROOT,
            "ui_kits_root": UI_KITS_ROOT,
            "dir_kits_root": DIR_KITS_ROOT,
            "projects_root": proj_root,
            "rigs_root": rigs_root,
            "mod_root": mod_root,
        }
        updated = modular_character.add_slot_variant(
            mod_root,
            roots_map,
            char_id=cid,
            slot=slot,
            variant_id=vid,
            label=str(args.label or args.prompt.strip()[:36] or vid),
            png_b64=_png_b64_from_file(Path(cut_str)),
            equip_now=True,
            source_kind="ai_generated",
        )
        updated = modular_character.render_modular_clips(
            mod_root,
            rigs_root,
            cid,
            style_palette_ops=style_dir.get("palette_lock_ops") if style_dir.get("active") else None,
            outline_ops=style_dir.get("outline_ops") if style_dir.get("active") else None,
        )
        out_payload = {"ok": True, "mode": "part", "char_id": cid, "slot": slot, "variant_id": vid, "qa_summary": updated.get("qa_summary")}
        _write_modular_summary_outputs(out_payload, jdir, summary_path, args.summary_out)
        print(f"[ModChar] Added AI gear `{vid}` onto slot `{slot}` for `{cid}`", flush=True)
        return 0

    # --- mode == "paperdoll" ---
    pos, neg = build_modular_paperdoll_prompt(
        args.prompt,
        style_dna=style_dna,
        rig_id=args.rig_id,
    )
    if style_dir.get("active"):
        pos, neg = style_guide.inject_style_into_prompt(pos, neg, style_dir, using_style_refs=False)

    char_name = str(args.name or "Modular AI Hero").strip()
    cid_arg = str(args.char_id or "").strip() or None
    manifest_path = jdir / "manifest.json"
    summary_path = jdir / "batch_summary.json"
    defaults = {
        "quant": "q4",
        "clipDevice": "default",
        "noLightning": is_pbr,
        "steps": 20 if is_pbr else 8,
        "cfg": 3.5 if is_pbr else 1.0,
        "width": 768,
        "height": 768,
        "cutout": "birefnet",
        "exportSize": 384,
        "padMargin": 16,
        "negative": neg,
    }
    if style_dir.get("active") and style_dir.get("style_lora"):
        defaults["styleLora"] = style_dir["style_lora"]
    if style_dir.get("active") and style_dir.get("palette_lock_ops"):
        defaults["paletteLockOps"] = style_dir["palette_lock_ops"]

    manifest = {
        "projectId": pid or None,
        "defaults": defaults,
        "stills": [{
            "name": modular_character.sanitize_slug(char_name),
            "out": str(jdir),
            "seed": int(args.seed),
            "prompt": pos,
        }],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if args.dry_run:
        out_payload = {"ok": True, "dry_run": True, "mode": "paperdoll", "manifest": manifest}
        if args.summary_out:
            Path(args.summary_out).write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
        print(json.dumps(out_payload, indent=2))
        return 0

    _run_studio_batch([str(manifest_path), "--two-phase-cond", "--summary-out", str(summary_path)])
    batch_sum = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = batch_sum.get("fusions") or batch_sum.get("stills") or []
    if not rows:
        raise RuntimeError("studio batch produced no paperdoll still output")
    cut_str = rows[0].get("cutout_png") or rows[0].get("raw_png")
    if not cut_str or not Path(cut_str).is_file():
        raise RuntimeError("Generated paperdoll cutout PNG missing")

    created = modular_character.create_modular_character(
        mod_root,
        rigs_root,
        name=char_name,
        char_id=cid_arg,
        rig_id=args.rig_id,
        project_id=pid,
        cell_size=max(64, min(384, int(args.cell_size))),
        pixel_crisp=bool(args.pixel_crisp),
        source_sprite_path=Path(cut_str),
        render_default_clips=True,
    )
    if pid:
        projects.attach_modular_character_to_project(proj_root, pid, created["id"])
    out_payload = {"ok": True, "mode": "paperdoll", "char_id": created["id"], "qa_summary": created.get("qa_summary")}
    _write_modular_summary_outputs(out_payload, jdir, summary_path, args.summary_out)
    print(f"[ModChar] Generated modular paperdoll hero `{created['id']}` (deform={created.get('deform_mode')})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
