"""Project Style LoRA capability discovery, ComfyUI LoRA listing, and dataset export."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import re
import time
from typing import Any
import zipfile

from PIL import Image

try:
    from studio_runtime import directional_character, export_formats, style_guide, world_kit
except ImportError:
    import directional_character  # type: ignore[no-redef]
    import export_formats  # type: ignore[no-redef]
    import style_guide  # type: ignore[no-redef]
    import world_kit  # type: ignore[no-redef]

SAFE_TOKEN_RE = re.compile(r"[^A-Za-z0-9_]+")
BUILTIN_LORA_MARKERS = ("lightning", "lightx2v")
ALLOWED_DATASET_RESOLUTIONS = (512, 768, 1024)
ALLOWED_DATASET_BUCKETS = (256, 384, 512, 768, 1024)
ALLOWED_BASE_MODELS: dict[str, str] = {
    "qwen_2512": "Qwen/Qwen-Image-2512",
    "qwen_edit_2511": "Qwen/Qwen-Image-Edit-2511",
    "flux_1_dev": "black-forest-labs/FLUX.1-dev",
}
MATTE_BG_RGB = (27, 30, 36)


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _is_builtin_lora(filename: str) -> bool:
    low = filename.lower()
    return any(m in low for m in BUILTIN_LORA_MARKERS)


def list_available_loras(loras_dir: Path) -> list[dict[str, Any]]:
    """List installed .safetensors LoRAs cleanly separated into built-in speed vs custom style LoRAs."""
    if not loras_dir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for fp in sorted(loras_dir.iterdir(), key=lambda p: p.name.lower()):
        if not fp.is_file() or fp.suffix.lower() != ".safetensors":
            continue
        st = fp.stat()
        out.append({
            "name": fp.name,
            "size_bytes": int(st.st_size),
            "size_mb": round(st.st_size / (1024.0 * 1024.0), 2),
            "builtin": _is_builtin_lora(fp.name),
            "modified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(st.st_mtime)),
        })
    return out


def inspect_lora_training_capabilities(loras_dir: Path) -> dict[str, Any]:
    """Inspect installed Python/LoRA stack honestly without fabricating unavailable training support."""
    pkgs = ("torch", "safetensors", "peft", "diffusers", "accelerate", "bitsandbytes")
    installed = {pkg: bool(importlib.util.find_spec(pkg) is not None) for pkg in pkgs}
    required_train = ("torch", "safetensors", "peft", "diffusers", "accelerate")
    missing = [pkg for pkg in required_train if not installed[pkg]]
    loras = list_available_loras(loras_dir)
    custom = [x for x in loras if not x["builtin"]]
    ready = len(missing) == 0
    return {
        "ok": True,
        "ready_for_local_training": ready,
        "installed_packages": installed,
        "missing_packages": missing,
        "available_loras": loras,
        "custom_loras": custom,
        "recommended_trainer": "ai-toolkit / kohya_ss",
        "status_note": (
            "Local Diffusers/PEFT trainer packages available."
            if ready
            else (
                "ComfyUI LoRA inference loading is active, while in-container LoRA weight training requires "
                + ", ".join(missing)
                + ". Export ready-to-train 1024x1024 captioned datasets & ai-toolkit configs here, then drop the trained .safetensors into models/loras/."
            )
        ),
    }


def _clean_subject_hint(hint: str) -> str:
    """Strip internal job timestamps, quant tags, and sizing suffixes into clean caption prose."""
    txt = str(hint or "").strip()
    if not txt:
        return ""
    txt = re.sub(r"^\d{8}(?:_\d{6})?_", "", txt)
    txt = re.sub(r"_(?:concept|style|variant|fast|import)_(?:nvfp4|q4|q6|klein|src|auto)?.*$", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"_(?:rgba|pixel\d+)_\d+$", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"_s-?\d+$", "", txt)
    txt = re.sub(r"[_-]+", " ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def _rejected_in_job_review(jdir: Path, filename: str) -> tuple[bool, bool]:
    rpath = jdir / "review.json"
    if not rpath.is_file():
        return False, False
    try:
        raw = json.loads(rpath.read_text(encoding="utf-8"))
        assets = raw.get("assets") or {}
    except Exception:
        return False, False
    stem = Path(filename).stem
    for aid, rec in assets.items():
        if not isinstance(rec, dict):
            continue
        if aid == filename or stem.startswith(aid.split(":", 1)[-1]):
            st = str(rec.get("state") or "").lower()
            return st == "rejected", st == "approved"
    return False, False


def _collect_project_dataset_sources(
    project: dict[str, Any],
    roots: dict[str, Path],
    *,
    include_unapproved: bool = False,
) -> list[tuple[Path, str, str]]:
    """Collect deduplicated `(image_path, source_tag, subject_hint)` entries from project refs and linked assets."""
    seen: set[str] = set()
    collected: list[tuple[Path, str, str]] = []

    def _add(p: Path | None, tag: str, hint: str) -> None:
        if p is None or not p.is_file():
            return
        try:
            key = str(p.resolve()).lower()
        except Exception:
            key = str(p).lower()
        if key not in seen:
            seen.add(key)
            collected.append((p, tag, hint))

    # 1. Explicit project reference library images
    for ref_p in style_guide.resolve_project_reference_paths(project, roots, max_refs=32):
        _add(ref_p, "reference", _clean_subject_hint(ref_p.stem))

    # 2. Linked batch jobs (cutout stills)
    jobs_root = roots.get("jobs_root")
    if jobs_root and jobs_root.is_dir():
        for jid in project.get("linked_jobs") or []:
            jdir = jobs_root / str(jid)
            if not jdir.is_dir():
                continue
            for cand in sorted(jdir.iterdir()):
                nm = cand.name
                if cand.is_file() and cand.suffix.lower() == ".png" and ("_rgba_" in nm or "_pixel" in nm):
                    rejected, approved = _rejected_in_job_review(jdir, nm)
                    if rejected or (not include_unapproved and not approved):
                        continue
                    subject = _clean_subject_hint(cand.stem)
                    _add(cand, f"job:{jid}", subject)

    # 3. Linked world kit props
    worlds_root = roots.get("worlds_root")
    if worlds_root and worlds_root.is_dir():
        for wid in project.get("linked_world_kits") or []:
            wk = world_kit.get_world_kit(worlds_root, str(wid))
            if not wk:
                continue
            wdir = world_kit.safe_world_dir(worlds_root, str(wid))
            for comp in wk.get("components") or []:
                if comp.get("kind") != "prop" or not comp.get("file"):
                    continue
                st = str(comp.get("review_state") or "pending").lower()
                if st == "rejected" or (not include_unapproved and st != "approved"):
                    continue
                _add(wdir / comp["file"], f"world:{wid}", _clean_subject_hint(str(comp.get("prompt") or comp.get("name") or comp["id"])))

    # 4. Linked directional character kits (south + east views as representative keyframes)
    dir_root = roots.get("dir_kits_root")
    if dir_root and dir_root.is_dir():
        for did in project.get("linked_directional_kits") or []:
            dk = directional_character.get_directional_kit(dir_root, str(did))
            if not dk:
                continue
            ddir = directional_character.safe_dir_kit_dir(dir_root, str(did))
            st = str(dk.get("review_state") or "pending").lower()
            if st == "rejected" or (not include_unapproved and st != "approved"):
                continue
            for drec in dk.get("directions") or []:
                if drec.get("direction") in {"s", "e"} and drec.get("file"):
                    _add(ddir / drec["file"], f"dir:{did}:{drec['direction']}", f"{_clean_subject_hint(str(dk.get('name', did)))} {drec['direction']} view")

    return collected


def _select_native_bucket(w: int, h: int, max_res: int) -> int:
    span = max(int(w), int(h), 1)
    for bucket in ALLOWED_DATASET_BUCKETS:
        if bucket <= max_res and span <= max(32, int(round(bucket * 0.90))):
            return bucket
    return max_res


def _render_matte_training_square(
    src_path: Path,
    resolution: int,
    *,
    return_mask: bool = False,
) -> Image.Image | tuple[Image.Image, Image.Image]:
    with Image.open(src_path) as im:
        rgba = im.convert("RGBA")
    bucket = _select_native_bucket(rgba.width, rgba.height, resolution)
    canvas = Image.new("RGBA", (bucket, bucket), (*MATTE_BG_RGB, 255))
    max_span = max(32, int(round(bucket * 0.86)))
    scale = min(1.0, max_span / max(1, rgba.width), max_span / max(1, rgba.height))
    nw = max(1, int(round(rgba.width * scale)))
    nh = max(1, int(round(rgba.height * scale)))
    resized = rgba if (nw == rgba.width and nh == rgba.height) else rgba.resize((nw, nh), Image.Resampling.LANCZOS)
    dest = ((bucket - nw) // 2, (bucket - nh) // 2)
    canvas.alpha_composite(resized, dest=dest)
    rgb_img = canvas.convert("RGB")
    if not return_mask:
        return rgb_img
    mask_canvas = Image.new("L", (bucket, bucket), 0)
    mask_canvas.paste(resized.getchannel("A"), dest)
    return rgb_img, mask_canvas


def prepare_project_lora_dataset(
    project: dict[str, Any],
    roots: dict[str, Path],
    out_root: Path,
    *,
    trigger_token: str | None = None,
    resolution: int = 1024,
    include_unapproved: bool = False,
    base_model: str = "qwen_2512",
) -> dict[str, Any]:
    """Curate multi-bucket matte captioned PNGs, alpha loss masks, ai-toolkit YAML, and ZIP for project LoRA training."""
    if not isinstance(project, dict) or not project.get("id"):
        raise ValueError("Valid project object is required")
    pid = str(project["id"])
    res = int(resolution) if int(resolution) in ALLOWED_DATASET_RESOLUTIONS else 1024
    raw_tok = str(trigger_token or f"gas_{pid}").strip()
    clean_tok = SAFE_TOKEN_RE.sub("_", raw_tok).strip("_") or f"gas_{pid}"
    model_key = str(base_model or "qwen_2512").strip()
    model_norm = model_key.lower()
    if model_norm in ALLOWED_BASE_MODELS:
        model_id = model_norm
        model_repo = ALLOWED_BASE_MODELS[model_norm]
    elif "/" in model_key and len(model_key) <= 120:
        model_id = model_key
        model_repo = model_key
    else:
        model_id = "qwen_2512"
        model_repo = ALLOWED_BASE_MODELS["qwen_2512"]

    sources = _collect_project_dataset_sources(project, roots, include_unapproved=include_unapproved)
    if not sources:
        raise ValueError("Project has no eligible reference or linked asset images to export a LoRA dataset")

    sg = style_guide.normalize_style_guide(project.get("style_guide"))
    palette_phrases = [style_guide.hex_to_color_phrase(hx) for hx in (project.get("palette") or [])[:5]]
    style_bits = [
        sg.get("art_direction") or f"{project.get('name', pid)} 2D game art style",
        sg.get("shading_style", "").replace("_", " ") if sg.get("shading_style") != "auto" else "",
        sg.get("line_style", "").replace("_", " ") if sg.get("line_style") != "none" else "",
        sg.get("lighting") or "",
        (", ".join(palette_phrases) + " color palette") if palette_phrases else "",
    ]
    style_tail = ", ".join(b.strip() for b in style_bits if b and b.strip())

    ds_dir = (out_root / pid).resolve()
    ds_dir.relative_to(out_root.resolve())
    img_dir = ds_dir / "images"
    mask_dir = ds_dir / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    for folder in (img_dir, mask_dir):
        for old in folder.glob("*"):
            if old.is_file():
                old.unlink()

    records: list[dict[str, Any]] = []
    for idx, (src_p, tag, hint) in enumerate(sources, start=1):
        stem = SAFE_TOKEN_RE.sub("_", f"{idx:03d}_{src_p.stem}").strip("_")[:64]
        out_img = img_dir / f"{stem}.png"
        out_mask = mask_dir / f"{stem}.png"
        out_txt = img_dir / f"{stem}.txt"
        rendered_pair = _render_matte_training_square(src_p, res, return_mask=True)
        assert isinstance(rendered_pair, tuple)
        rendered, rendered_mask = rendered_pair
        rendered.save(out_img, "PNG")
        rendered_mask.save(out_mask, "PNG")
        clean_hint = _clean_subject_hint(hint)
        cap_parts = [clean_tok]
        if clean_hint:
            cap_parts.append(clean_hint)
        if style_tail:
            cap_parts.append(style_tail)
        caption = ", ".join(cap_parts)
        out_txt.write_text(caption + "\n", encoding="utf-8")
        records.append({
            "image": f"images/{out_img.name}",
            "mask": f"masks/{out_mask.name}",
            "caption_file": f"images/{out_txt.name}",
            "caption": caption,
            "source": tag,
            "bucket_size": int(rendered.width),
        })

    res_buckets = "[256, 384, 512, 768, 1024]" if res >= 512 else "[256]"
    _arch_map = {
        "qwen_2512": "qwen_image",
        "qwen_edit_2511": "qwen_image_edit",
        "flux_1_dev": "flux",
        "flux2_dev": "flux",
        "flux_dev": "flux",
        "sdxl": "sdxl",
    }
    id_low = str(model_id or "").lower()
    repo_low = str(model_repo or "").lower()
    fallback_arch = "qwen_image" if "qwen" in repo_low else ("flux" if ("flux" in id_low or "flux" in repo_low) else "sdxl")
    model_arch = _arch_map.get(id_low, fallback_arch)
    yaml_text = (
        "# Generated by GameAssetStudio Slice 31 — Compatible with ostris/ai-toolkit & kohya_ss\n"
        f"job: extension\n"
        f"config:\n"
        f"  name: {pid}_style_lora\n"
        f"  process:\n"
        f"    - type: sd_trainer\n"
        f"      training_folder: output/{pid}_style_lora\n"
        f"      device: cuda:0\n"
        f"      trigger_word: {clean_tok}\n"
        f"      network:\n"
        f"        type: lora\n"
        f"        linear: 16\n"
        f"        linear_alpha: 16\n"
        f"      datasets:\n"
        f"        - folder_path: ./images\n"
        f"          mask_path: ./masks\n"
        f"          mask_loss: true\n"
        f"          caption_ext: txt\n"
        f"          cache_latents_to_disk: true\n"
        f"          resolution: {res_buckets}\n"
        f"      train:\n"
        f"        batch_size: 1\n"
        f"        steps: 1200\n"
        f"        lr: 1e-4\n"
        f"        dtype: bf16\n"
        f"      model:\n"
        f"        name_or_path: {model_repo}\n"
        f"        arch: {model_arch}\n"
        f"        quantize: true\n"
    )
    yaml_path = ds_dir / "train_config_aitoolkit.yaml"
    yaml_path.write_text(yaml_text, encoding="utf-8")

    manifest = {
        "schema_version": 2,
        "project_id": pid,
        "project_name": project.get("name"),
        "trigger_token": clean_tok,
        "base_model": model_id,
        "base_model_repo": model_repo,
        "resolution": res,
        "buckets": [b for b in ALLOWED_DATASET_BUCKETS if b <= res],
        "include_unapproved": bool(include_unapproved),
        "sample_count": len(records),
        "created_at": _now_iso(),
        "style_guide": sg,
        "palette": project.get("palette") or [],
        "samples": records,
    }
    manifest_path = ds_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    from studio_runtime import resource_locks  # noqa: PLC0415

    zip_path = ds_dir / f"{pid}_lora_dataset.zip"
    tmp_zip = resource_locks.unique_tmp_path(zip_path, ".tmp.zip")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(manifest_path, arcname="dataset_manifest.json", compress_type=zipfile.ZIP_DEFLATED)
        zf.write(yaml_path, arcname="train_config_aitoolkit.yaml", compress_type=zipfile.ZIP_DEFLATED)
        for rec in records:
            zf.write(ds_dir / rec["image"], arcname=rec["image"], compress_type=export_formats.zip_compression_for(rec["image"]))
            zf.write(ds_dir / rec["mask"], arcname=rec["mask"], compress_type=export_formats.zip_compression_for(rec["mask"]))
            zf.write(ds_dir / rec["caption_file"], arcname=rec["caption_file"], compress_type=zipfile.ZIP_DEFLATED)
    os.replace(tmp_zip, zip_path)

    return {
        "ok": True,
        "project_id": pid,
        "trigger_token": clean_tok,
        "base_model": model_id,
        "base_model_repo": model_repo,
        "resolution": res,
        "sample_count": len(records),
        "mask_count": len(records),
        "dataset_dir": str(ds_dir),
        "zip_path": str(zip_path),
        "zip_filename": zip_path.name,
        "yaml_path": str(yaml_path),
        "manifest_path": str(manifest_path),
        "download_url": f"/api/projects/{pid}/lora_dataset/download",
    }
