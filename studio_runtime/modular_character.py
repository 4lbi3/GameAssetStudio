"""Layered Equipment & Modular Character Rig Assembly, Rendering, Loadouts & QA."""

from __future__ import annotations

import base64
import copy
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

try:
    from studio_runtime import animation_rig, refinement, skinned_mesh, style_guide
except ImportError:
    import animation_rig  # type: ignore[no-redef]
    import refinement  # type: ignore[no-redef]
    import skinned_mesh  # type: ignore[no-redef]
    import style_guide  # type: ignore[no-redef]

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
VALID_REVIEW_STATES = {"pending", "approved", "rejected"}
VALID_RECOMMEND_STATES = {"approve", "reject", "needs_review"}
PARTS_REF_CANVAS = 256


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write_json_atomic(path: Path, data: Any) -> None:
    from studio_runtime import resource_locks  # noqa: PLC0415

    resource_locks.atomic_write_json(path, data)


def _save_png_atomic(im: Image.Image, path: Path) -> None:
    from studio_runtime import resource_locks  # noqa: PLC0415

    resource_locks.atomic_save_png(im, path)


def validate_safe_id(raw: Any, field_name: str = "char_id") -> str:
    val = str(raw or "").strip()
    if (
        not val
        or val in (".", "..")
        or ".." in val
        or "/" in val
        or "\\" in val
        or not SAFE_ID_RE.match(val)
    ):
        raise ValueError(f"Invalid {field_name}: {raw!r}")
    return val


def sanitize_slug(name: str, fallback: str = "modular_hero") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(name or "").strip().lower()).strip("_-")
    return cleaned[:44] if cleaned else fallback


def safe_mod_char_dir(mod_root: Path, char_id: str) -> Path:
    cid = validate_safe_id(char_id, "char_id")
    root = mod_root.resolve()
    target = (root / cid).resolve()
    target.relative_to(root)
    if target == root:
        raise ValueError("Invalid modular character directory path")
    return target


def safe_mod_char_asset_path(mod_root: Path, char_id: str, relpath: str) -> Path:
    cdir = safe_mod_char_dir(mod_root, char_id)
    cleaned = str(relpath or "").replace("\\", "/").lstrip("/")
    if not cleaned or ".." in cleaned.split("/"):
        raise ValueError(f"Invalid asset path: {relpath!r}")
    target = (cdir / cleaned).resolve()
    target.relative_to(cdir)
    return target


# --- Default Slot Definitions per Rig Archetype ---


DEFAULT_SLOTS_BY_ARCHETYPE: dict[str, list[dict[str, Any]]] = {
    "humanoid": [
        {"slot": "cape_back", "bone_id": "cape_back", "z_bias": -2, "required": False},
        {"slot": "back_arm", "bone_id": "back_arm", "z_bias": 0, "required": True},
        {"slot": "back_leg", "bone_id": "back_leg", "z_bias": 0, "required": True},
        {"slot": "torso", "bone_id": "torso", "z_bias": 0, "required": True},
        {"slot": "front_leg", "bone_id": "front_leg", "z_bias": 0, "required": True},
        {"slot": "armor", "bone_id": "torso", "z_bias": 3, "required": False},
        {"slot": "head", "bone_id": "head", "z_bias": 0, "required": True},
        {"slot": "helmet", "bone_id": "head", "z_bias": 4, "required": False},
        {"slot": "shield", "bone_id": "shield_socket", "z_bias": 0, "required": False},
        {"slot": "front_arm", "bone_id": "front_arm", "z_bias": 0, "required": True},
        {"slot": "weapon", "bone_id": "weapon_socket", "z_bias": 0, "required": False},
    ],
    "quadruped": [
        {"slot": "tail", "bone_id": "tail", "z_bias": 0, "required": False},
        {"slot": "hind_far_leg", "bone_id": "hind_far_leg", "z_bias": 0, "required": True},
        {"slot": "front_far_leg", "bone_id": "front_far_leg", "z_bias": 0, "required": True},
        {"slot": "body", "bone_id": "body", "z_bias": 0, "required": True},
        {"slot": "saddle_armor", "bone_id": "saddle_armor", "z_bias": 2, "required": False},
        {"slot": "hind_near_leg", "bone_id": "hind_near_leg", "z_bias": 0, "required": True},
        {"slot": "front_near_leg", "bone_id": "front_near_leg", "z_bias": 0, "required": True},
        {"slot": "head", "bone_id": "head", "z_bias": 0, "required": True},
    ],
    "flying": [
        {"slot": "far_wing", "bone_id": "far_wing", "z_bias": 0, "required": True},
        {"slot": "tail", "bone_id": "tail", "z_bias": 0, "required": False},
        {"slot": "talons", "bone_id": "talons", "z_bias": 0, "required": True},
        {"slot": "body", "bone_id": "body", "z_bias": 0, "required": True},
        {"slot": "head", "bone_id": "head", "z_bias": 0, "required": True},
        {"slot": "near_wing", "bone_id": "near_wing", "z_bias": 0, "required": True},
    ],
}


def _resolve_slot_bone_id(raw_bone_id: str, rig: dict[str, Any]) -> str:
    """Resolve slot bone ID against a rig's bone set (supporting both 11-bone standard and 15-bone IK rigs)."""
    valid_bones = {str(b.get("id") or "") for b in (rig.get("bones") or [])}
    bid = str(raw_bone_id or "").strip()
    if bid in valid_bones:
        return bid
    fallback_map = {
        "back_arm": "back_upper_arm",
        "front_arm": "front_upper_arm",
        "back_leg": "back_thigh",
        "front_leg": "front_thigh",
        "cape_back": "chest" if "chest" in valid_bones else "torso",
        "armor": "chest" if "chest" in valid_bones else "torso",
    }
    mapped = fallback_map.get(bid, "")
    if mapped in valid_bones:
        return mapped
    if "torso" in valid_bones:
        return "torso"
    return next(iter(valid_bones), bid)


# --- Starter Crisp Multi-Variant Part Generator ---


def _hex_rgba(hx: str, a: int = 255) -> tuple[int, int, int, int]:
    c = str(hx or "#6B7280").strip().lstrip("#")
    if len(c) != 6:
        return (107, 114, 128, a)
    return (int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16), a)


def _tint_image(im: Image.Image, hex_color: str | None) -> Image.Image:
    if not hex_color or not re.match(r"^#[0-9A-Fa-f]{6}$", str(hex_color).strip()):
        return im
    tr, tg, tb, _ = _hex_rgba(hex_color)
    arr = np.asarray(im.convert("RGBA"), dtype=np.float32).copy()
    arr[:, :, 0] = np.clip(arr[:, :, 0] * (tr / 255.0) * 1.25, 0, 255)
    arr[:, :, 1] = np.clip(arr[:, :, 1] * (tg / 255.0) * 1.25, 0, 255)
    arr[:, :, 2] = np.clip(arr[:, :, 2] * (tb / 255.0) * 1.25, 0, 255)
    arr[arr[:, :, 3] == 0, :3] = 0
    return Image.fromarray(arr.astype(np.uint8), "RGBA")


def _crop_part_with_pivot(canvas: Image.Image, pivot_xy: tuple[float, float]) -> tuple[Image.Image, float, float]:
    """Crop drawn part around non-transparent bbox preserving local attachment pivot."""
    arr = np.asarray(canvas, dtype=np.uint8)
    ys, xs = np.where(arr[:, :, 3] > 8)
    if ys.size == 0 or xs.size == 0:
        im = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
        return im, 16.0, 16.0
    x0 = max(0, int(xs.min()) - 2)
    y0 = max(0, int(ys.min()) - 2)
    x1 = min(canvas.width, int(xs.max()) + 3)
    y1 = min(canvas.height, int(ys.max()) + 3)
    crop = canvas.crop((x0, y0, x1, y1))
    return crop, float(pivot_xy[0] - x0), float(pivot_xy[1] - y0)


def _draw_humanoid_starter_parts(palette: list[str] | None = None) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, str]]]:
    c_primary = _hex_rgba(palette[0]) if palette and len(palette) > 0 else (68, 124, 92, 255)
    c_accent = _hex_rgba(palette[1]) if palette and len(palette) > 1 else (218, 174, 72, 255)
    ink = (20, 24, 34, 255)

    parts_by_slot: dict[str, list[dict[str, Any]]] = {s["slot"]: [] for s in DEFAULT_SLOTS_BY_ARCHETYPE["humanoid"]}

    def _add(slot: str, vid: str, label: str, im: Image.Image, px: float, py: float, *, bone_id: str, ox: float = 0.0, oy: float = 0.0, scale: float = 1.0) -> None:
        parts_by_slot[slot].append({
            "variant_id": vid,
            "label": label,
            "bone_id": bone_id,
            "image": im,
            "pivot_x": round(px, 2),
            "pivot_y": round(py, 2),
            "ref_canvas": PARTS_REF_CANVAS,
            "offset_x": ox,
            "offset_y": oy,
            "scale": scale,
            "source_kind": "starter_layered",
        })

    # 1. Cape Back variants (pivot at neck/shoulder (28, 12))
    for vid, lbl, fill in (("crimson_cape", "Crimson Cloak", (166, 44, 52, 255)), ("ranger_mantle", "Forest Mantle", (56, 114, 74, 255))):
        cv = Image.new("RGBA", (96, 128), (0, 0, 0, 0))
        d = ImageDraw.Draw(cv)
        d.polygon([(46, 10), (72, 16), (48, 106), (12, 98), (24, 26)], fill=fill, outline=ink)
        d.line([(40, 22), (26, 90)], fill=(255, 255, 255, 70), width=3)
        im, px, py = _crop_part_with_pivot(cv, (48, 14))
        _add("cape_back", vid, lbl, im, px, py, bone_id="cape_back")

    # 2. Legs (back & front boots, pivot top hip (20, 8))
    for slot, vid, lbl, tone in (
        ("back_leg", "plate_greave_back", "Iron Greave (Back)", (94, 104, 120, 255)),
        ("front_leg", "plate_greave_front", "Iron Greave (Front)", (126, 138, 158, 255)),
    ):
        cv = Image.new("RGBA", (64, 96), (0, 0, 0, 0))
        d = ImageDraw.Draw(cv)
        d.rounded_rectangle((18, 8, 36, 48), radius=6, fill=tone, outline=ink, width=2)
        d.rounded_rectangle((16, 42, 46, 68), radius=6, fill=(76, 56, 44, 255), outline=ink, width=2)
        im, px, py = _crop_part_with_pivot(cv, (27, 12))
        _add(slot, vid, lbl, im, px, py, bone_id=slot)

    # 3. Torso base
    for vid, lbl, fill in (("knight_tunic", "Tabard Tunic", c_primary), ("wanderer_vest", "Leather Tunic", (118, 82, 54, 255))):
        cv = Image.new("RGBA", (96, 96), (0, 0, 0, 0))
        d = ImageDraw.Draw(cv)
        d.rounded_rectangle((22, 14, 70, 68), radius=10, fill=fill, outline=ink, width=3)
        d.rectangle((22, 50, 70, 60), fill=(72, 48, 30, 255), outline=ink, width=2)
        d.rectangle((40, 48, 52, 62), fill=c_accent, outline=ink, width=2)
        im, px, py = _crop_part_with_pivot(cv, (46, 62))
        _add("torso", vid, lbl, im, px, py, bone_id="torso")

    # 4. Chest Armor overlay (swappable on torso)
    cv_arm1 = Image.new("RGBA", (96, 96), (0, 0, 0, 0))
    d1 = ImageDraw.Draw(cv_arm1)
    d1.polygon([(20, 18), (74, 18), (66, 56), (28, 56)], fill=(154, 166, 184, 255), outline=ink)
    d1.ellipse((14, 10, 38, 32), fill=(182, 194, 212, 255), outline=ink, width=2)
    d1.ellipse((56, 10, 80, 32), fill=(182, 194, 212, 255), outline=ink, width=2)
    d1.line([(47, 20), (47, 52)], fill=c_accent, width=3)
    im_arm1, px, py = _crop_part_with_pivot(cv_arm1, (47, 60))
    _add("armor", "iron_cuirass", "Steel Cuirass & Pauldrons", im_arm1, px, py, bone_id="torso")

    cv_arm2 = Image.new("RGBA", (96, 96), (0, 0, 0, 0))
    d2 = ImageDraw.Draw(cv_arm2)
    d2.polygon([(20, 14), (74, 14), (78, 66), (18, 66)], fill=(62, 84, 152, 255), outline=ink)
    d2.polygon([(34, 14), (60, 14), (47, 40)], fill=(124, 214, 246, 255), outline=ink)
    im_arm2, px, py = _crop_part_with_pivot(cv_arm2, (47, 60))
    _add("armor", "arcane_mantle", "Arcane Runed Vestments", im_arm2, px, py, bone_id="torso")

    # 5. Head
    cv_head = Image.new("RGBA", (80, 80), (0, 0, 0, 0))
    dh = ImageDraw.Draw(cv_head)
    dh.ellipse((20, 18, 60, 58), fill=(228, 186, 150, 255), outline=ink, width=3)
    dh.ellipse((43, 33, 49, 41), fill=(30, 36, 48, 255))
    dh.rectangle((22, 16, 56, 26), fill=(76, 52, 36, 255), outline=ink, width=2)
    im_h, px, py = _crop_part_with_pivot(cv_head, (40, 52))
    _add("head", "hero_face", "Hero Head", im_h, px, py, bone_id="head")

    # 6. Helmet variants (swappable on head)
    cv_helm1 = Image.new("RGBA", (96, 96), (0, 0, 0, 0))
    dhl1 = ImageDraw.Draw(cv_helm1)
    dhl1.chord((22, 14, 72, 62), 180, 360, fill=(166, 178, 196, 255), outline=ink, width=3)
    dhl1.rectangle((24, 34, 70, 54), fill=(138, 148, 166, 255), outline=ink, width=2)
    dhl1.rectangle((48, 39, 68, 45), fill=(24, 28, 36, 255))
    dhl1.polygon([(30, 16), (48, 4), (60, 16)], fill=(208, 62, 66, 255), outline=ink)
    im_hl1, px, py = _crop_part_with_pivot(cv_helm1, (47, 56))
    _add("helmet", "iron_helm", "Plumed Knight Helm", im_hl1, px, py, bone_id="head")

    cv_helm2 = Image.new("RGBA", (96, 96), (0, 0, 0, 0))
    dhl2 = ImageDraw.Draw(cv_helm2)
    dhl2.polygon([(12, 24), (48, 8), (74, 26), (68, 56), (20, 54)], fill=(48, 108, 72, 255), outline=ink)
    dhl2.line([(16, 24), (48, 10), (70, 26)], fill=c_accent, width=3)
    im_hl2, px, py = _crop_part_with_pivot(cv_helm2, (47, 56))
    _add("helmet", "ranger_hood", "Shadow Ranger Hood", im_hl2, px, py, bone_id="head")

    # 7. Arms (back & front)
    for slot, vid, lbl, fill in (
        ("back_arm", "armored_gauntlet_back", "Vambrace (Back)", (108, 118, 136, 255)),
        ("front_arm", "armored_gauntlet_front", "Vambrace (Front)", (152, 164, 184, 255)),
    ):
        cv_a = Image.new("RGBA", (64, 80), (0, 0, 0, 0))
        da = ImageDraw.Draw(cv_a)
        da.rounded_rectangle((18, 10, 36, 46), radius=6, fill=fill, outline=ink, width=2)
        da.ellipse((18, 42, 36, 56), fill=(196, 158, 120, 255), outline=ink, width=2)
        im_a, px, py = _crop_part_with_pivot(cv_a, (27, 14))
        _add(slot, vid, lbl, im_a, px, py, bone_id=slot)

    # 8. Shield variants
    cv_s1 = Image.new("RGBA", (80, 88), (0, 0, 0, 0))
    ds1 = ImageDraw.Draw(cv_s1)
    ds1.polygon([(20, 14), (60, 14), (56, 56), (40, 74), (24, 56)], fill=(64, 118, 186, 255), outline=c_accent)
    ds1.line([(40, 18), (40, 68)], fill=(230, 240, 255, 220), width=4)
    im_s1, px, py = _crop_part_with_pivot(cv_s1, (40, 42))
    _add("shield", "kite_shield", "Royal Kite Shield", im_s1, px, py, bone_id="shield_socket")

    cv_s2 = Image.new("RGBA", (80, 88), (0, 0, 0, 0))
    ds2 = ImageDraw.Draw(cv_s2)
    ds2.ellipse((18, 22, 62, 66), fill=(138, 92, 50, 255), outline=ink, width=3)
    ds2.ellipse((32, 36, 48, 52), fill=(182, 192, 206, 255), outline=ink, width=2)
    im_s2, px, py = _crop_part_with_pivot(cv_s2, (40, 44))
    _add("shield", "oak_buckler", "Iron-Rimmed Buckler", im_s2, px, py, bone_id="shield_socket")

    # 9. Weapon variants (pivot in weapon grip near bottom of handle!)
    cv_w1 = Image.new("RGBA", (96, 112), (0, 0, 0, 0))
    dw1 = ImageDraw.Draw(cv_w1)
    dw1.polygon([(44, 6), (52, 6), (54, 70), (42, 70)], fill=(206, 218, 232, 255), outline=ink)
    dw1.rectangle((32, 68, 64, 76), fill=c_accent, outline=ink, width=2)
    dw1.rectangle((44, 76, 52, 96), fill=(104, 66, 40, 255), outline=ink, width=2)
    im_w1, px, py = _crop_part_with_pivot(cv_w1, (48, 84))
    _add("weapon", "steel_blade", "Steel Broadsword", im_w1, px, py, bone_id="weapon_socket")

    cv_w2 = Image.new("RGBA", (96, 112), (0, 0, 0, 0))
    dw2 = ImageDraw.Draw(cv_w2)
    dw2.rectangle((45, 22, 51, 98), fill=(116, 78, 48, 255), outline=ink, width=2)
    dw2.polygon([(48, 4), (62, 18), (48, 32), (34, 18)], fill=(86, 218, 252, 255), outline=(22, 78, 120, 255))
    dw2.ellipse((42, 12, 54, 24), fill=(210, 248, 255, 255))
    im_w2, px, py = _crop_part_with_pivot(cv_w2, (48, 72))
    _add("weapon", "frost_staff", "Frost Crystal Staff", im_w2, px, py, bone_id="weapon_socket")

    cv_w3 = Image.new("RGBA", (96, 112), (0, 0, 0, 0))
    dw3 = ImageDraw.Draw(cv_w3)
    dw3.rectangle((44, 16, 52, 98), fill=(96, 62, 38, 255), outline=ink, width=2)
    dw3.polygon([(48, 18), (78, 8), (82, 42), (48, 34)], fill=(168, 178, 192, 255), outline=ink)
    dw3.polygon([(48, 18), (22, 12), (24, 38), (48, 34)], fill=(142, 152, 168, 255), outline=ink)
    im_w3, px, py = _crop_part_with_pivot(cv_w3, (48, 78))
    _add("weapon", "heavy_axe", "Double-Bitted Battleaxe", im_w3, px, py, bone_id="weapon_socket")

    loadouts = {
        "paladin": {
            "cape_back": "crimson_cape",
            "back_arm": "armored_gauntlet_back",
            "back_leg": "plate_greave_back",
            "torso": "knight_tunic",
            "front_leg": "plate_greave_front",
            "armor": "iron_cuirass",
            "head": "hero_face",
            "helmet": "iron_helm",
            "shield": "kite_shield",
            "front_arm": "armored_gauntlet_front",
            "weapon": "steel_blade",
        },
        "mage": {
            "cape_back": "ranger_mantle",
            "back_arm": "armored_gauntlet_back",
            "back_leg": "plate_greave_back",
            "torso": "knight_tunic",
            "front_leg": "plate_greave_front",
            "armor": "arcane_mantle",
            "head": "hero_face",
            "helmet": "ranger_hood",
            "shield": "none",
            "front_arm": "armored_gauntlet_front",
            "weapon": "frost_staff",
        },
        "berserker": {
            "cape_back": "crimson_cape",
            "back_arm": "armored_gauntlet_back",
            "back_leg": "plate_greave_back",
            "torso": "wanderer_vest",
            "front_leg": "plate_greave_front",
            "armor": "none",
            "head": "hero_face",
            "helmet": "none",
            "shield": "oak_buckler",
            "front_arm": "armored_gauntlet_front",
            "weapon": "heavy_axe",
        },
    }
    return parts_by_slot, loadouts


def _draw_creature_starter_parts(archetype: str, palette: list[str] | None = None) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, str]]]:
    c_body = _hex_rgba(palette[0]) if palette else (112, 86, 68, 255)
    c_acc = _hex_rgba(palette[1]) if palette and len(palette) > 1 else (196, 152, 72, 255)
    ink = (22, 24, 32, 255)

    slots_def = DEFAULT_SLOTS_BY_ARCHETYPE.get(archetype, DEFAULT_SLOTS_BY_ARCHETYPE["quadruped"])
    parts_by_slot: dict[str, list[dict[str, Any]]] = {s["slot"]: [] for s in slots_def}

    def _add(slot: str, vid: str, lbl: str, im: Image.Image, px: float, py: float, bone_id: str) -> None:
        parts_by_slot[slot].append({
            "variant_id": vid, "label": lbl, "bone_id": bone_id,
            "image": im, "pivot_x": round(px, 2), "pivot_y": round(py, 2),
            "ref_canvas": PARTS_REF_CANVAS, "offset_x": 0.0, "offset_y": 0.0,
            "scale": 1.0, "source_kind": "starter_layered",
        })

    if archetype == "quadruped":
        cv_b = Image.new("RGBA", (140, 88), (0, 0, 0, 0))
        db = ImageDraw.Draw(cv_b)
        db.ellipse((14, 16, 126, 72), fill=c_body, outline=ink, width=3)
        im_b, px, py = _crop_part_with_pivot(cv_b, (70, 44))
        _add("body", "beast_hide", "Beast Hide", im_b, px, py, "body")

        cv_h = Image.new("RGBA", (88, 80), (0, 0, 0, 0))
        dh = ImageDraw.Draw(cv_h)
        dh.ellipse((18, 20, 68, 60), fill=c_body, outline=ink, width=3)
        dh.polygon([(48, 36), (82, 22), (60, 48)], fill=(235, 224, 198, 255), outline=ink)
        im_h, px, py = _crop_part_with_pivot(cv_h, (32, 42))
        _add("head", "horned_head", "Tusked Head", im_h, px, py, "head")

        cv_t = Image.new("RGBA", (64, 56), (0, 0, 0, 0))
        ImageDraw.Draw(cv_t).polygon([(48, 28), (10, 16), (18, 34)], fill=c_acc, outline=ink)
        im_t, px, py = _crop_part_with_pivot(cv_t, (46, 28))
        _add("tail", "tuft_tail", "Tufted Tail", im_t, px, py, "tail")

        for leg_slot in ("hind_far_leg", "front_far_leg", "hind_near_leg", "front_near_leg"):
            cv_l = Image.new("RGBA", (48, 72), (0, 0, 0, 0))
            dl = ImageDraw.Draw(cv_l)
            dl.rounded_rectangle((16, 8, 32, 54), radius=5, fill=c_body, outline=ink, width=2)
            dl.rectangle((14, 48, 34, 58), fill=(48, 42, 44, 255), outline=ink)
            im_l, px, py = _crop_part_with_pivot(cv_l, (24, 12))
            _add(leg_slot, f"{leg_slot}_base", "Hoofed Leg", im_l, px, py, leg_slot)

        for vid, lbl, fill in (("iron_barding", "Iron War Barding", (148, 160, 178, 255)), ("leather_saddle", "Expedition Saddle", c_acc)):
            cv_sa = Image.new("RGBA", (88, 64), (0, 0, 0, 0))
            ImageDraw.Draw(cv_sa).rounded_rectangle((14, 16, 74, 52), radius=8, fill=fill, outline=ink, width=2)
            im_sa, px, py = _crop_part_with_pivot(cv_sa, (44, 30))
            _add("saddle_armor", vid, lbl, im_sa, px, py, "saddle_armor")

        loadouts = {
            "war_beast": {"body": "beast_hide", "head": "horned_head", "tail": "tuft_tail", "hind_far_leg": "hind_far_leg_base", "front_far_leg": "front_far_leg_base", "hind_near_leg": "hind_near_leg_base", "front_near_leg": "front_near_leg_base", "saddle_armor": "iron_barding"},
            "wild_beast": {"body": "beast_hide", "head": "horned_head", "tail": "tuft_tail", "hind_far_leg": "hind_far_leg_base", "front_far_leg": "front_far_leg_base", "hind_near_leg": "hind_near_leg_base", "front_near_leg": "front_near_leg_base", "saddle_armor": "none"},
        }
        return parts_by_slot, loadouts

    # flying archetype
    cv_b = Image.new("RGBA", (96, 88), (0, 0, 0, 0))
    ImageDraw.Draw(cv_b).ellipse((22, 16, 74, 70), fill=c_body, outline=ink, width=3)
    im_b, px, py = _crop_part_with_pivot(cv_b, (48, 44))
    _add("body", "feathered_body", "Plumed Torso", im_b, px, py, "body")

    for wslot, fill in (("far_wing", (82, 102, 146, 255)), ("near_wing", (118, 152, 208, 255))):
        cv_w = Image.new("RGBA", (112, 88), (0, 0, 0, 0))
        ImageDraw.Draw(cv_w).polygon([(88, 50), (14, 14), (24, 54), (62, 68)], fill=fill, outline=ink)
        im_w, px, py = _crop_part_with_pivot(cv_w, (84, 52))
        _add(wslot, f"{wslot}_pinions", "Storm Pinions", im_w, px, py, wslot)

    cv_h = Image.new("RGBA", (72, 72), (0, 0, 0, 0))
    dh = ImageDraw.Draw(cv_h)
    dh.ellipse((16, 16, 54, 54), fill=(158, 186, 224, 255), outline=ink, width=3)
    dh.polygon([(50, 32), (66, 38), (50, 46)], fill=c_acc, outline=ink)
    im_h, px, py = _crop_part_with_pivot(cv_h, (28, 44))
    _add("head", "crest_head", "Crested Head", im_h, px, py, "head")

    cv_t = Image.new("RGBA", (64, 56), (0, 0, 0, 0))
    ImageDraw.Draw(cv_t).polygon([(52, 24), (8, 12), (16, 42)], fill=c_body, outline=ink)
    im_t, px, py = _crop_part_with_pivot(cv_t, (50, 26))
    _add("tail", "fan_tail", "Tail Feathers", im_t, px, py, "tail")

    cv_tl = Image.new("RGBA", (56, 56), (0, 0, 0, 0))
    dt = ImageDraw.Draw(cv_tl)
    dt.line([(28, 10), (22, 34), (16, 44)], fill=c_acc, width=4)
    dt.line([(28, 10), (34, 34), (40, 44)], fill=c_acc, width=4)
    im_tl, px, py = _crop_part_with_pivot(cv_tl, (28, 12))
    _add("talons", "sharp_talons", "Bronze Talons", im_tl, px, py, "talons")

    loadouts = {
        "default": {"far_wing": "far_wing_pinions", "tail": "fan_tail", "talons": "sharp_talons", "body": "feathered_body", "head": "crest_head", "near_wing": "near_wing_pinions"},
    }
    return parts_by_slot, loadouts


def generate_starter_parts(
    rig: dict[str, Any],
    *,
    palette: list[str] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, str]]]:
    arch = str(rig.get("archetype") or "humanoid").strip().lower()
    if arch == "humanoid":
        return _draw_humanoid_starter_parts(palette=palette)
    return _draw_creature_starter_parts(arch, palette=palette)


# --- Affine Articulated Frame Compositing ---


def _mat_mul(m1: tuple[float, float, float, float, float, float], m2: tuple[float, float, float, float, float, float]) -> tuple[float, float, float, float, float, float]:
    a1, b1, tx1, c1, d1, ty1 = m1
    a2, b2, tx2, c2, d2, ty2 = m2
    return (
        a1 * a2 + b1 * c2,
        a1 * b2 + b1 * d2,
        a1 * tx2 + b1 * ty2 + tx1,
        c1 * a2 + d1 * c2,
        c1 * b2 + d1 * d2,
        c1 * tx2 + d1 * ty2 + ty1,
    )


def _invert_affine(m: tuple[float, float, float, float, float, float]) -> tuple[float, float, float, float, float, float]:
    a, b, tx, c, d, ty = m
    det = a * d - b * c
    if abs(det) < 1e-8:
        return (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    ia = d / det
    ib = -b / det
    itx = (b * ty - d * tx) / det
    ic = -c / det
    id_ = a / det
    ity = (c * tx - a * ty) / det
    return (ia, ib, itx, ic, id_, ity)


def _normalize_dopesheet_overrides(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize persistent modular rig setup offsets, dopesheet keyframes, and frame events."""
    if not isinstance(raw, dict):
        return {"bone_rot": {}, "bone_scale": {}, "clips": {}}
    bone_rot: dict[str, float] = {}
    br_in = raw.get("bone_rot") if isinstance(raw.get("bone_rot"), dict) else raw.get("boneRot")
    if isinstance(br_in, dict):
        for bid, val in br_in.items():
            bid_clean = validate_safe_id(bid, "bone_id")
            fval = float(val or 0.0)
            if math.isfinite(fval):
                bone_rot[bid_clean] = round(max(-180.0, min(180.0, fval)), 3)

    bone_scale: dict[str, float] = {}
    bs_in = raw.get("bone_scale") if isinstance(raw.get("bone_scale"), dict) else raw.get("boneScale")
    if isinstance(bs_in, dict):
        for bid, val in bs_in.items():
            bid_clean = validate_safe_id(bid, "bone_id")
            fval = float(val if val is not None else 1.0)
            if math.isfinite(fval):
                bone_scale[bid_clean] = round(max(0.25, min(2.5, fval)), 4)

    clips_out: dict[str, Any] = {}
    clips_in = raw.get("clips") if isinstance(raw.get("clips"), dict) else {}
    for cname, cdata in clips_in.items():
        if not isinstance(cdata, dict):
            continue
        c_clean = sanitize_slug(str(cname or "idle"), fallback="idle")
        fc = max(2, min(32, int(cdata.get("frameCount") if cdata.get("frameCount") is not None else cdata.get("frame_count", 16))))
        easing = str(cdata.get("easing") or "ease_in_out").strip().lower()
        if easing not in ("linear", "ease_in_out", "step"):
            easing = "ease_in_out"
        kfs_out: dict[str, dict[str, dict[str, float]]] = {}
        kfs_in = cdata.get("keyframes") if isinstance(cdata.get("keyframes"), dict) else {}
        for bid, track in kfs_in.items():
            if not isinstance(track, dict):
                continue
            bid_clean = validate_safe_id(bid, "bone_id")
            track_clean: dict[str, dict[str, float]] = {}
            for fi_k, kf_val in track.items():
                if not isinstance(kf_val, dict):
                    continue
                try:
                    fi = max(0, min(fc - 1, int(fi_k)))
                except (TypeError, ValueError):
                    continue
                dx = float(kf_val.get("dx", 0.0))
                dy = float(kf_val.get("dy", 0.0))
                rot = float(kf_val.get("rot", 0.0))
                sc = float(kf_val.get("scale", 1.0))
                if all(math.isfinite(x) for x in (dx, dy, rot, sc)):
                    track_clean[str(fi)] = {
                        "dx": round(max(-0.5, min(0.5, dx)), 4),
                        "dy": round(max(-0.5, min(0.5, dy)), 4),
                        "rot": round(max(-180.0, min(180.0, rot)), 3),
                        "scale": round(max(0.25, min(2.5, sc)), 4),
                    }
            if track_clean:
                kfs_out[bid_clean] = track_clean
        ev_out: dict[str, str] = {}
        ev_in = cdata.get("events") if isinstance(cdata.get("events"), dict) else {}
        for fi_k, ev_name in ev_in.items():
            try:
                fi = max(0, min(fc - 1, int(fi_k)))
            except (TypeError, ValueError):
                continue
            cleaned_ev = str(ev_name or "").strip()[:64]
            if cleaned_ev:
                ev_out[str(fi)] = cleaned_ev
        clips_out[c_clean] = {
            "frameCount": fc,
            "easing": easing,
            "keyframes": kfs_out,
            "events": ev_out,
        }
    return {"bone_rot": bone_rot, "bone_scale": bone_scale, "clips": clips_out}


def _apply_dopesheet_overrides_to_pose(
    pose: dict[str, dict[str, Any]],
    char_data: dict[str, Any],
    action: str,
    t: float,
    *,
    flip_w: bool = False,
) -> None:
    """Blend persisted dopesheet keyframe offsets/rotations/scales onto an evaluated pose."""
    d_ovr = char_data.get("dopesheet_overrides")
    if not isinstance(d_ovr, dict):
        return
    base_rot = d_ovr.get("bone_rot") if isinstance(d_ovr.get("bone_rot"), dict) else {}
    base_scale = d_ovr.get("bone_scale") if isinstance(d_ovr.get("bone_scale"), dict) else {}
    clips = d_ovr.get("clips") if isinstance(d_ovr.get("clips"), dict) else {}
    c_key = sanitize_slug(str(action or "idle"), fallback="idle")
    c_data = clips.get(c_key) if isinstance(clips.get(c_key), dict) else None

    fc = int((c_data or {}).get("frameCount") or 16)
    easing = str((c_data or {}).get("easing") or "ease_in_out")
    kfs_all = (c_data or {}).get("keyframes") if isinstance((c_data or {}).get("keyframes"), dict) else {}
    frame_float = max(0.0, min(float(fc - 1), float(t) * max(1, fc - 1)))

    for bid, bp in pose.items():
        if not isinstance(bp, dict):
            continue
        dx, dy = 0.0, 0.0
        rot = float(base_rot.get(bid, 0.0))
        scale = float(base_scale.get(bid, 1.0))

        track = kfs_all.get(bid) if isinstance(kfs_all, dict) else None
        if isinstance(track, dict) and track:
            pts = sorted((int(k), v) for k, v in track.items() if str(k).lstrip("-").isdigit() and isinstance(v, dict))
            if pts:
                if len(pts) == 1 or frame_float <= pts[0][0]:
                    picked = pts[0][1]
                elif frame_float >= pts[-1][0]:
                    picked = pts[-1][1]
                else:
                    a_i, a_v = pts[0]
                    b_i, b_v = pts[-1]
                    for idx in range(len(pts) - 1):
                        if pts[idx][0] <= frame_float <= pts[idx + 1][0]:
                            a_i, a_v = pts[idx]
                            b_i, b_v = pts[idx + 1]
                            break
                    raw_u = (frame_float - a_i) / max(1e-4, float(b_i - a_i))
                    if easing == "step":
                        u = 0.0
                    elif easing == "ease_in_out":
                        u = 2.0 * raw_u * raw_u if raw_u < 0.5 else 1.0 - pow(-2.0 * raw_u + 2.0, 2.0) / 2.0
                    else:
                        u = raw_u
                    picked = {
                        "dx": float(a_v.get("dx", 0.0)) + (float(b_v.get("dx", 0.0)) - float(a_v.get("dx", 0.0))) * u,
                        "dy": float(a_v.get("dy", 0.0)) + (float(b_v.get("dy", 0.0)) - float(a_v.get("dy", 0.0))) * u,
                        "rot": float(a_v.get("rot", 0.0)) + (float(b_v.get("rot", 0.0)) - float(a_v.get("rot", 0.0))) * u,
                        "scale": float(a_v.get("scale", 1.0)) + (float(b_v.get("scale", 1.0)) - float(a_v.get("scale", 1.0))) * u,
                    }
                dx = float(picked.get("dx", 0.0))
                dy = float(picked.get("dy", 0.0))
                rot = float(picked.get("rot", rot))
                scale = float(picked.get("scale", scale))

        if abs(dx) > 1e-6 or abs(dy) > 1e-6 or abs(rot) > 1e-4 or abs(scale - 1.0) > 1e-4:
            sign = -1.0 if flip_w else 1.0
            bp["world_x"] = float(bp.get("world_x", 0.5)) + dx * sign
            bp["world_y"] = float(bp.get("world_y", 0.5)) + dy
            bp["world_angle_deg"] = float(bp.get("world_angle_deg", 0.0)) + rot * sign
            bp["local_angle_deg"] = float(bp.get("local_angle_deg", 0.0)) + rot * sign
            bp["sx"] = float(bp.get("sx", 1.0)) * scale
            bp["sy"] = float(bp.get("sy", 1.0)) * scale


def render_modular_frame(
    cdir: Path,
    char_data: dict[str, Any],
    rig: dict[str, Any],
    *,
    action: str = "idle",
    t: float = 0.0,
    direction: str = "e",
    loadout: str | None = None,
    cell_size: int = 256,
    pixel_crisp: bool = False,
    style_palette_ops: dict[str, Any] | None = None,
    outline_ops: dict[str, Any] | None = None,
    show_skeleton: bool = False,
    _part_cache: dict[Any, Any] | None = None,
) -> Image.Image:
    """Compose one articulated frame from geodesic skinned body mesh and/or equipped layered PNG parts."""
    csz = max(64, min(512, int(cell_size)))
    d = str(direction or "e").strip().lower()
    flip_w = d in ("w", "nw", "sw")
    bone_overrides = char_data.get("bone_overrides") if isinstance(char_data.get("bone_overrides"), dict) else None
    pivot_overrides = char_data.get("pivot_overrides") if isinstance(char_data.get("pivot_overrides"), dict) else {}
    pose = animation_rig.evaluate_rig_pose(
        rig,
        action,
        t,
        direction=d,
        bone_overrides=bone_overrides,
    )
    _apply_dopesheet_overrides_to_pose(pose, char_data, action, t, flip_w=flip_w)

    loadouts = char_data.get("loadouts") or {}
    lo_name = str(loadout or char_data.get("active_loadout") or next(iter(loadouts.keys()), "default")).strip()
    active_map = dict(loadouts.get(lo_name) or next(iter(loadouts.values()), {}))

    slots = char_data.get("slots") or []
    tints = char_data.get("slot_tints") or {}

    def _slot_sort_key(s: dict[str, Any]) -> tuple[int, str]:
        bid = _resolve_slot_bone_id(str(s.get("bone_id") or ""), rig)
        z = int((pose.get(bid) or {}).get("z", 40)) + int(s.get("z_bias", 0))
        return (z, str(s.get("slot") or ""))

    ordered_slots = sorted(slots, key=_slot_sort_key)
    resample = Image.Resampling.NEAREST if pixel_crisp else Image.Resampling.BICUBIC
    frame = Image.new("RGBA", (csz, csz), (0, 0, 0, 0))

    scale_to_canvas = (csz, 0.0, 0.0, 0.0, csz, 0.0)
    scale_from_canvas = (1.0 / csz, 0.0, 0.0, 0.0, 1.0 / csz, 0.0)

    # Check if active visible loadout uses heuristic_split body slots AND has valid geodesic skinned mesh files
    skinned_mesh_rel = str(char_data.get("skinned_mesh_file") or "").strip()
    skinned_hero_rel = str(char_data.get("skinned_hero_file") or "").strip()
    active_variants_by_slot: dict[str, dict[str, Any]] = {}
    has_active_heuristic = False
    for s in ordered_slots:
        if s.get("visible", True) is False:
            continue
        sname = str(s.get("slot") or "")
        chosen_vid = str(active_map.get(sname) or s.get("equipped") or "")
        if not chosen_vid or chosen_vid == "none":
            continue
        variant = next((v for v in (s.get("variants") or []) if str(v.get("variant_id")) == chosen_vid), None)
        if variant:
            active_variants_by_slot[sname] = variant
            if str(variant.get("source_kind") or "") == "heuristic_split":
                has_active_heuristic = True

    use_geodesic_skin = False
    if has_active_heuristic and skinned_mesh_rel and skinned_hero_rel:
        sm_path = (cdir / skinned_mesh_rel).resolve()
        sh_path = (cdir / skinned_hero_rel).resolve()
        if sm_path.is_file() and sh_path.is_file():
            cache_m_key = ("__skinned_mesh__", str(sm_path))
            cache_h_key = ("__skinned_hero__", str(sh_path))
            mesh_data = _part_cache.get(cache_m_key) if _part_cache is not None else None
            hero_im = _part_cache.get(cache_h_key) if _part_cache is not None else None
            if mesh_data is None:
                mesh_data = json.loads(sm_path.read_text(encoding="utf-8"))
                if _part_cache is not None:
                    _part_cache[cache_m_key] = mesh_data
            if hero_im is None:
                with Image.open(sh_path) as shim:
                    hero_im = shim.convert("RGBA")
                if _part_cache is not None:
                    _part_cache[cache_h_key] = hero_im
            if mesh_data and mesh_data.get("triangles"):
                overridden_bones: set[str] = set()
                for s_chk in ordered_slots:
                    sn_chk = str(s_chk.get("slot") or "")
                    v_chk = active_variants_by_slot.get(sn_chk)
                    if v_chk and str(v_chk.get("source_kind") or "") != "heuristic_split":
                        b_ovr = _resolve_slot_bone_id(str(v_chk.get("bone_id") or s_chk.get("bone_id") or ""), rig)
                        if b_ovr:
                            overridden_bones.add(b_ovr)
                deformed = skinned_mesh.rasterize_skinned_mesh(
                    hero_im,
                    mesh_data,
                    pose,
                    out_size=csz,
                    flip_w=flip_w,
                    pixel_crisp=pixel_crisp,
                    exclude_bones=(overridden_bones or None),
                )
                frame.alpha_composite(deformed)
                use_geodesic_skin = True

    for s in ordered_slots:
        sname = str(s.get("slot") or "")
        variant = active_variants_by_slot.get(sname)
        if not variant:
            continue
        if use_geodesic_skin and str(variant.get("source_kind") or "") == "heuristic_split":
            continue
        part_rel = str(variant.get("file") or "")
        if not part_rel:
            continue
        ppath = (cdir / part_rel).resolve()
        if not ppath.is_file():
            continue

        bid = _resolve_slot_bone_id(str(variant.get("bone_id") or s.get("bone_id") or ""), rig)
        bpose = pose.get(bid)
        if not bpose:
            continue

        tint = tints.get(slot_name := sname) or variant.get("tint_hex")
        tint_str = str(tint or "")
        cache_key = (str(ppath), tint_str, flip_w)
        part_im = _part_cache.get(cache_key) if _part_cache is not None else None
        if part_im is None:
            with Image.open(ppath) as pim:
                part_im = pim.convert("RGBA")
            if tint:
                part_im = _tint_image(part_im, tint_str)
            if flip_w:
                part_im = part_im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if _part_cache is not None:
                _part_cache[cache_key] = part_im

        pov = pivot_overrides.get(sname) if isinstance(pivot_overrides.get(sname), dict) else {}
        px_loc = float(pov.get("pivot_x", variant.get("pivot_x", part_im.width * 0.5)))
        py_loc = float(pov.get("pivot_y", variant.get("pivot_y", part_im.height * 0.5)))
        ox_norm = float(pov.get("offset_x", variant.get("offset_x", 0.0)))
        oy_norm = float(pov.get("offset_y", variant.get("offset_y", 0.0)))
        ref_canvas = max(32.0, float(variant.get("ref_canvas", PARTS_REF_CANVAS)))
        part_scale = float(variant.get("scale", 1.0)) * (csz / ref_canvas)

        if flip_w:
            px_loc = float(part_im.width) - px_loc
            ox_norm = -ox_norm

        bx_px = float(bpose["rest_x"]) * csz + ox_norm * csz
        by_px = float(bpose["rest_y"]) * csz + oy_norm * csz

        m_part_to_rest = _mat_mul(
            (1.0, 0.0, bx_px, 0.0, 1.0, by_px),
            _mat_mul(
                (part_scale, 0.0, 0.0, 0.0, part_scale, 0.0),
                (1.0, 0.0, -px_loc, 0.0, 1.0, -py_loc),
            ),
        )
        m_world_norm = tuple(float(v) for v in bpose["matrix"])
        m_world_px = _mat_mul(scale_to_canvas, _mat_mul(m_world_norm, scale_from_canvas))  # type: ignore[arg-type]
        fwd = _mat_mul(m_world_px, m_part_to_rest)
        inv = _invert_affine(fwd)
        warped = part_im.transform((csz, csz), Image.Transform.AFFINE, inv, resample=resample)
        frame.alpha_composite(warped)

    if style_palette_ops and float(style_palette_ops.get("strength") or 0.0) > 0.0 and style_palette_ops.get("palette"):
        frame = style_guide.apply_palette_lock(
            frame,
            style_palette_ops["palette"],
            strength=float(style_palette_ops.get("strength") or 0.35),
            dither=bool(style_palette_ops.get("dither", False)),
        )

    opx = int((outline_ops or {}).get("outline_px") or 0)
    if opx > 0:
        arr = np.asarray(frame, dtype=np.uint8)
        arr = refinement._apply_outline_rgba(
            arr,
            opx,
            str((outline_ops or {}).get("outline_mode") or "outer"),
            str((outline_ops or {}).get("outline_color") or "#141820"),
        )
        frame = Image.fromarray(arr, "RGBA")

    if show_skeleton:
        draw = ImageDraw.Draw(frame)
        for bid, bp in pose.items():
            wx = bp["world_x"] * csz
            wy = bp["world_y"] * csz
            par = bp.get("parent")
            if par and par in pose:
                px_p = pose[par]["world_x"] * csz
                py_p = pose[par]["world_y"] * csz
                draw.line([(px_p, py_p), (wx, wy)], fill=(56, 189, 248, 210), width=2)
            draw.ellipse((wx - 3, wy - 3, wx + 3, wy + 3), fill=(250, 204, 21, 255), outline=(15, 23, 42, 255))

    return frame


# --- CRUD, Loadouts, Variant Attachment & Heuristic Import ---


def _hydrate_modular_character(data: dict[str, Any], mod_root: Path | None = None) -> dict[str, Any]:
    out = copy.deepcopy(data)
    cid = out["id"]
    for s in out.get("slots", []):
        for v in s.get("variants", []):
            rel = str(v.get("file") or "")
            v["preview_url"] = f"/api/modular_characters/{cid}/assets/{rel}" if rel else ""
    for c in out.get("clips", []):
        c["sheet_url"] = f"/api/modular_characters/{cid}/assets/{c['sheet_file']}" if c.get("sheet_file") else ""
        c["gif_url"] = f"/api/modular_characters/{cid}/assets/{c['gif_file']}" if c.get("gif_file") else ""
    cpre = str(out.get("contact_sheet_file") or "")
    out["contact_sheet_url"] = f"/api/modular_characters/{cid}/assets/{cpre}" if cpre else ""
    sm_rel = str(out.get("skinned_mesh_file") or "")
    sh_rel = str(out.get("skinned_hero_file") or "")
    out["skinned_mesh_url"] = f"/api/modular_characters/{cid}/assets/{sm_rel}" if sm_rel else ""
    out["skinned_hero_url"] = f"/api/modular_characters/{cid}/assets/{sh_rel}" if sh_rel else ""
    if mod_root is not None and sm_rel:
        try:
            sm_path = (safe_mod_char_dir(mod_root, cid) / sm_rel).resolve()
            if sm_path.is_file():
                sm_data = json.loads(sm_path.read_text(encoding="utf-8"))
                rpx = sm_data.get("rest_pose_px")
                mw = max(1.0, float(sm_data.get("width") or 1.0))
                mh = max(1.0, float(sm_data.get("height") or 1.0))
                if isinstance(rpx, dict) and rpx:
                    norm_pose: dict[str, list[float]] = {}
                    for bid, pt in rpx.items():
                        if isinstance(pt, dict) and "x" in pt and "y" in pt:
                            norm_pose[str(bid)] = [round(float(pt["x"]) / mw, 4), round(float(pt["y"]) / mh, 4)]
                        elif isinstance(pt, (list, tuple)) and len(pt) >= 2:
                            norm_pose[str(bid)] = [round(float(pt[0]) / mw, 4), round(float(pt[1]) / mh, 4)]
                    if norm_pose:
                        out["skinned_mesh_rest_pose_norm"] = norm_pose
        except Exception:
            pass
    return out


def save_modular_character_raw(mod_root: Path, data: dict[str, Any]) -> dict[str, Any]:
    cdir = safe_mod_char_dir(mod_root, data["id"])
    clean = copy.deepcopy(data)
    for s in clean.get("slots", []):
        for v in s.get("variants", []):
            v.pop("preview_url", None)
    for c in clean.get("clips", []):
        c.pop("sheet_url", None)
        c.pop("gif_url", None)
    clean.pop("contact_sheet_url", None)
    clean.pop("skinned_mesh_url", None)
    clean.pop("skinned_hero_url", None)
    clean.pop("skinned_mesh_rest_pose_norm", None)
    clean["updated_at"] = _now_iso()
    _write_json_atomic(cdir / "modular_character.json", clean)
    return _hydrate_modular_character(clean, mod_root=mod_root)


def get_modular_character(mod_root: Path, char_id: str) -> dict[str, Any] | None:
    cdir = safe_mod_char_dir(mod_root, char_id)
    cfile = cdir / "modular_character.json"
    if not cfile.is_file():
        return None
    data = json.loads(cfile.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return None
    data["id"] = str(data.get("id") or char_id)
    return _hydrate_modular_character(data, mod_root=mod_root)


def list_modular_characters(mod_root: Path, project_id: str = "") -> list[dict[str, Any]]:
    if not mod_root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for cdir in mod_root.iterdir():
        if not cdir.is_dir():
            continue
        cfile = cdir / "modular_character.json"
        if not cfile.is_file():
            continue
        try:
            data = json.loads(cfile.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
            if project_id and str(data.get("project_id") or "") != project_id:
                continue
            data["id"] = str(data.get("id") or cdir.name)
            out.append(_hydrate_modular_character(data, mod_root=mod_root))
        except Exception:
            continue
    out.sort(key=lambda r: (str(r.get("updated_at") or ""), str(r.get("id") or "")), reverse=True)
    return out


def delete_modular_character(mod_root: Path, char_id: str) -> dict[str, Any]:
    cdir = safe_mod_char_dir(mod_root, char_id)
    if not (cdir / "modular_character.json").is_file():
        raise FileNotFoundError(f"Unknown modular character: {char_id}")
    shutil.rmtree(cdir)
    return {"ok": True, "deleted": True, "char_id": char_id}


def apply_sprite_heuristic_layers(
    cdir: Path,
    char_data: dict[str, Any],
    rig: dict[str, Any],
    sprite_im: Image.Image,
    *,
    variant_id: str = "hero_sprite",
    variant_label: str = "Hero Sprite Layer",
) -> None:
    """Slice a flat RGBA hero sprite into joint-pivoted anatomical layers and activate hero_sprite loadout."""
    rgba = sprite_im.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8)
    ys, xs = np.where(arr[:, :, 3] > 20)
    if ys.size == 0 or xs.size == 0:
        return
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    fg = rgba.crop((x0, y0, x1, y1))

    # Normalize hero sprite onto a PARTS_REF_CANVAS workspace aligned to skeleton ground (y=0.90)
    max_w = int(PARTS_REF_CANVAS * 0.72)
    max_h = int(PARTS_REF_CANVAS * 0.78)
    scale = min(max_w / max(1, fg.width), max_h / max(1, fg.height))
    rw = max(8, int(round(fg.width * scale)))
    rh = max(8, int(round(fg.height * scale)))
    resample = Image.Resampling.NEAREST if char_data.get("pixel_crisp") else Image.Resampling.LANCZOS
    fg_scaled = fg.resize((rw, rh), resample)

    hero_canvas = Image.new("RGBA", (PARTS_REF_CANVAS, PARTS_REF_CANVAS), (0, 0, 0, 0))
    fx0 = (PARTS_REF_CANVAS - rw) // 2
    fy0 = max(6, int(round(PARTS_REF_CANVAS * 0.90)) - rh)
    hero_canvas.alpha_composite(fg_scaled, (fx0, fy0))
    fx1 = fx0 + rw
    fy1 = fy0 + rh
    fw = max(1, fx1 - fx0)
    fh = max(1, fy1 - fy0)

    arch = str(rig.get("archetype") or char_data.get("archetype") or "humanoid")
    if arch == "quadruped":
        band_boxes = {
            "head": (fx0 + int(fw * 0.56), fy0, fx1, fy0 + int(fh * 0.65)),
            "tail": (fx0, fy0 + int(fh * 0.20), fx0 + int(fw * 0.34), fy0 + int(fh * 0.74)),
            "body": (fx0 + int(fw * 0.22), fy0 + int(fh * 0.20), fx0 + int(fw * 0.72), fy0 + int(fh * 0.68)),
            "hind_far_leg": (fx0 + int(fw * 0.14), fy0 + int(fh * 0.56), fx0 + int(fw * 0.40), fy1),
            "hind_near_leg": (fx0 + int(fw * 0.24), fy0 + int(fh * 0.56), fx0 + int(fw * 0.50), fy1),
            "front_far_leg": (fx0 + int(fw * 0.52), fy0 + int(fh * 0.56), fx0 + int(fw * 0.78), fy1),
            "front_near_leg": (fx0 + int(fw * 0.60), fy0 + int(fh * 0.56), fx1, fy1),
        }
    elif arch == "flying":
        band_boxes = {
            "far_wing": (fx0, fy0, fx0 + int(fw * 0.62), fy0 + int(fh * 0.58)),
            "near_wing": (fx0 + int(fw * 0.34), fy0, fx1, fy0 + int(fh * 0.62)),
            "head": (fx0 + int(fw * 0.50), fy0 + int(fh * 0.16), fx1, fy0 + int(fh * 0.56)),
            "body": (fx0 + int(fw * 0.24), fy0 + int(fh * 0.28), fx0 + int(fw * 0.72), fy0 + int(fh * 0.76)),
            "tail": (fx0, fy0 + int(fh * 0.44), fx0 + int(fw * 0.40), fy1),
            "talons": (fx0 + int(fw * 0.34), fy0 + int(fh * 0.60), fx0 + int(fw * 0.74), fy1),
        }
    else:
        band_boxes = {
            "head": (fx0 + int(fw * 0.25), fy0, fx0 + int(fw * 0.70), fy0 + int(fh * 0.29)),
            "cape_back": (fx0, fy0 + int(fh * 0.27), fx0 + int(fw * 0.27), fy0 + int(fh * 0.90)),
            "back_arm": (fx0 + int(fw * 0.16), fy0 + int(fh * 0.25), fx0 + int(fw * 0.34), fy0 + int(fh * 0.66)),
            "front_arm": (fx0 + int(fw * 0.68), fy0, fx1, fy0 + int(fh * 0.65)),
            "torso": (fx0 + int(fw * 0.23), fy0 + int(fh * 0.25), fx0 + int(fw * 0.72), fy0 + int(fh * 0.66)),
            "back_leg": (fx0 + int(fw * 0.24), fy0 + int(fh * 0.62), fx0 + int(fw * 0.51), fy1),
            "front_leg": (fx0 + int(fw * 0.49), fy0 + int(fh * 0.62), fx0 + int(fw * 0.84), fy1),
        }

    bone_rest_map: dict[str, tuple[float, float]] = {}
    for b in (rig.get("bones") or []):
        bone_rest_map[str(b.get("id") or "")] = (
            float(b.get("x", 0.5)) * PARTS_REF_CANVAS,
            float(b.get("y", 0.5)) * PARTS_REF_CANVAS,
        )

    smap = {s["slot"]: s for s in (char_data.get("slots") or [])}
    vid = validate_safe_id(variant_id, "variant_id")
    hero_lo: dict[str, str] = {}
    hero_canvas_arr = np.asarray(hero_canvas, dtype=np.uint8)

    for sname, sdict in smap.items():
        box = band_boxes.get(sname)
        if not box or box[2] <= box[0] or box[3] <= box[1]:
            hero_lo[sname] = "none"
            continue
        bx0 = max(0, min(PARTS_REF_CANVAS - 1, int(box[0])))
        by0 = max(0, min(PARTS_REF_CANVAS - 1, int(box[1])))
        bx1 = max(bx0 + 1, min(PARTS_REF_CANVAS, int(box[2])))
        by1 = max(by0 + 1, min(PARTS_REF_CANVAS, int(box[3])))
        sub_alpha = hero_canvas_arr[by0:by1, bx0:bx1, 3]
        pys, pxs = np.where(sub_alpha > 12)
        if pxs.size < 8:
            hero_lo[sname] = "none"
            continue
        tx0 = bx0 + int(pxs.min())
        ty0 = by0 + int(pys.min())
        tx1 = bx0 + int(pxs.max()) + 1
        ty1 = by0 + int(pys.max()) + 1
        crop = hero_canvas.crop((tx0, ty0, tx1, ty1))
        rel = f"parts/{sname}/{vid}.png"
        _save_png_atomic(crop, cdir / rel)

        bid = str(sdict.get("bone_id") or "")
        rx, ry = bone_rest_map.get(bid, ((tx0 + tx1) * 0.5, (ty0 + ty1) * 0.5))
        sdict["variants"] = [v for v in (sdict.get("variants") or []) if v.get("variant_id") != vid]
        sdict["variants"].append({
            "variant_id": vid,
            "label": variant_label,
            "file": rel,
            "bone_id": bid,
            "pivot_x": round(rx - tx0, 2),
            "pivot_y": round(ry - ty0, 2),
            "ref_canvas": PARTS_REF_CANVAS,
            "offset_x": 0.0,
            "offset_y": 0.0,
            "scale": 1.0,
            "source_kind": "heuristic_split",
        })
        sdict["equipped"] = vid
        hero_lo[sname] = vid

    for sname, sdict in smap.items():
        if sname not in hero_lo or hero_lo[sname] == "none":
            sdict["equipped"] = "none"
            hero_lo[sname] = "none"

    loadouts = dict(char_data.get("loadouts") or {})
    loadouts["hero_sprite"] = hero_lo
    char_data["loadouts"] = loadouts
    char_data["active_loadout"] = "hero_sprite"
    char_data["art_source"] = "hero_sprite"

    # Build continuous Geodesic Bone-Weighted Delaunay Skinned Mesh over canonical whole sprite
    bone_ovr = char_data.get("bone_overrides") if isinstance(char_data.get("bone_overrides"), dict) else None
    mesh_data, canonical_im = skinned_mesh.build_geodesic_skinned_mesh(
        rgba,
        rig,
        bone_overrides=bone_ovr,
        pixel_crisp=bool(char_data.get("pixel_crisp", False)),
    )
    if mesh_data.get("triangles"):
        _save_png_atomic(canonical_im, cdir / "parts" / "_skinned_hero.png")
        _write_json_atomic(cdir / "skinned_mesh.json", mesh_data)
        char_data["skinned_hero_file"] = "parts/_skinned_hero.png"
        char_data["skinned_mesh_file"] = "skinned_mesh.json"
        char_data["deform_mode"] = "geodesic_skinned_mesh"


def create_modular_character(
    mod_root: Path,
    rigs_root: Path,
    *,
    name: str,
    char_id: str | None = None,
    rig_id: str = "humanoid_standard",
    project_id: str = "",
    description: str = "",
    cell_size: int = 256,
    pixel_crisp: bool = False,
    palette: list[str] | None = None,
    source_sprite_path: Path | str | None = None,
    render_default_clips: bool = True,
) -> dict[str, Any]:
    clean_name = str(name or "").strip()
    if not clean_name:
        raise ValueError("Modular character name is required")
    rig = animation_rig.get_rig(rigs_root, rig_id)
    if rig is None:
        raise ValueError(f"Unknown rig_id: {rig_id}")

    mod_root.mkdir(parents=True, exist_ok=True)
    if char_id is not None and str(char_id).strip():
        cid = validate_safe_id(char_id, "char_id")
        cdir = safe_mod_char_dir(mod_root, cid)
        if (cdir / "modular_character.json").exists():
            raise FileExistsError(f"Modular character already exists: {cid}")
    else:
        base_slug = sanitize_slug(clean_name)
        cid = base_slug
        idx = 2
        while (safe_mod_char_dir(mod_root, cid) / "modular_character.json").exists():
            cid = f"{base_slug}_{idx}"
            idx += 1
        cdir = safe_mod_char_dir(mod_root, cid)

    csz = max(64, min(384, int(cell_size)))
    arch = str(rig.get("archetype") or "humanoid")
    starter_parts, starter_loadouts = generate_starter_parts(rig, palette=palette)
    slot_defs = DEFAULT_SLOTS_BY_ARCHETYPE.get(arch, DEFAULT_SLOTS_BY_ARCHETYPE["humanoid"])
    default_lo_name = next(iter(starter_loadouts.keys()), "default")
    default_lo = starter_loadouts.get(default_lo_name, {})

    slots_out: list[dict[str, Any]] = []
    for sdef in slot_defs:
        sname = sdef["slot"]
        resolved_bid = _resolve_slot_bone_id(str(sdef["bone_id"]), rig)
        vlist_out: list[dict[str, Any]] = []
        for p in starter_parts.get(sname, []):
            vid = validate_safe_id(p["variant_id"], "variant_id")
            rel = f"parts/{sname}/{vid}.png"
            _save_png_atomic(p["image"], cdir / rel)
            vlist_out.append({
                "variant_id": vid,
                "label": p["label"],
                "file": rel,
                "bone_id": _resolve_slot_bone_id(str(p["bone_id"]), rig),
                "pivot_x": p["pivot_x"],
                "pivot_y": p["pivot_y"],
                "ref_canvas": p["ref_canvas"],
                "offset_x": p["offset_x"],
                "offset_y": p["offset_y"],
                "scale": p["scale"],
                "source_kind": p["source_kind"],
            })
        slots_out.append({
            "slot": sname,
            "bone_id": resolved_bid,
            "z_bias": int(sdef.get("z_bias", 0)),
            "required": bool(sdef.get("required", False)),
            "visible": True,
            "equipped": str(default_lo.get(sname) or (vlist_out[0]["variant_id"] if vlist_out else "none")),
            "variants": vlist_out,
        })

    now = _now_iso()
    char_data: dict[str, Any] = {
        "schema_version": 1,
        "id": cid,
        "name": clean_name,
        "description": str(description or "").strip(),
        "project_id": str(project_id or "").strip() or None,
        "rig_id": rig["id"],
        "archetype": arch,
        "art_source": "starter_placeholder",
        "deform_mode": "segmented_fk",
        "source_sprite_file": None,
        "skinned_mesh_file": None,
        "skinned_hero_file": None,
        "cell_size": csz,
        "fps": 12,
        "pixel_crisp": bool(pixel_crisp),
        "active_loadout": default_lo_name,
        "loadouts": starter_loadouts,
        "slot_tints": {},
        "bone_overrides": {},
        "pivot_overrides": {},
        "dopesheet_overrides": {"bone_rot": {}, "bone_scale": {}, "clips": {}},
        "slots": slots_out,
        "clips": [],
        "contact_sheet_file": None,
        "review_state": "pending",
        "review_note": "",
        "review_updated_by": None,
        "review_updated_at": None,
        "approval_source": None,
        "agent_recommendation": None,
        "qa_summary": None,
        "created_at": now,
        "updated_at": now,
    }
    if source_sprite_path is not None and str(source_sprite_path).strip():
        sp_path = Path(source_sprite_path).resolve()
        if not sp_path.is_file():
            raise FileNotFoundError(f"Source hero sprite not found: {sp_path}")
        with Image.open(sp_path) as sim:
            apply_sprite_heuristic_layers(
                cdir,
                char_data,
                rig,
                sim,
                variant_id="hero_sprite",
                variant_label=f"Hero: {sp_path.stem}",
            )
        char_data["source_sprite_file"] = sp_path.name

    saved = save_modular_character_raw(mod_root, char_data)
    if render_default_clips:
        saved = render_modular_clips(
            mod_root,
            rigs_root,
            cid,
            actions=["idle", "walk", "attack", "jump"],
            transitions=["attack_to_idle", "walk_to_idle"],
            directions=["e", "s", "w"],
        )
    return saved


def update_modular_character(
    mod_root: Path,
    *,
    char_id: str,
    loadout: str | None = None,
    slot_equip: dict[str, str] | None = None,
    slot_tints: dict[str, str | None] | None = None,
    slot_visibility: dict[str, bool] | None = None,
    save_loadout_as: str | None = None,
    rig_id: str | None = None,
    pixel_crisp: bool | None = None,
    bone_overrides: dict[str, Any] | None = None,
    pivot_overrides: dict[str, Any] | None = None,
    dopesheet_overrides: dict[str, Any] | None = None,
    rigs_root: Path | None = None,
) -> dict[str, Any]:
    existing = get_modular_character(mod_root, char_id)
    if existing is None:
        raise FileNotFoundError(f"Unknown modular character: {char_id}")

    if rig_id is not None and str(rig_id).strip():
        existing["rig_id"] = validate_safe_id(rig_id, "rig_id")
    if pixel_crisp is not None:
        existing["pixel_crisp"] = bool(pixel_crisp)

    loadouts = dict(existing.get("loadouts") or {})
    if loadout is not None:
        lname = str(loadout).strip()
        if lname not in loadouts:
            raise ValueError(f"Unknown loadout `{lname}`; available: {sorted(loadouts.keys())}")
        existing["active_loadout"] = lname
        chosen_map = loadouts[lname]
        for s in existing.get("slots", []):
            sname = s["slot"]
            if sname in chosen_map:
                s["equipped"] = str(chosen_map[sname])

    if isinstance(slot_equip, dict):
        cur_lo_map = {s["slot"]: s.get("equipped", "none") for s in existing.get("slots", [])}
        for s in existing.get("slots", []):
            sname = s["slot"]
            if sname not in slot_equip:
                continue
            want_vid = str(slot_equip[sname] or "none").strip()
            valid_ids = {v["variant_id"] for v in s.get("variants", [])} | {"none"}
            if want_vid not in valid_ids:
                raise ValueError(f"Unknown variant `{want_vid}` for slot `{sname}`")
            s["equipped"] = want_vid
            cur_lo_map[sname] = want_vid
        act_lo = str(existing.get("active_loadout") or "default")
        loadouts[act_lo] = cur_lo_map

    if save_loadout_as and str(save_loadout_as).strip():
        new_lo = sanitize_slug(save_loadout_as, fallback="custom")
        loadouts[new_lo] = {s["slot"]: s.get("equipped", "none") for s in existing.get("slots", [])}
        existing["active_loadout"] = new_lo
    existing["loadouts"] = loadouts

    if isinstance(slot_tints, dict):
        tmap = dict(existing.get("slot_tints") or {})
        for sname, hex_val in slot_tints.items():
            if hex_val is None or str(hex_val).strip() == "":
                tmap.pop(str(sname), None)
            elif re.match(r"^#[0-9A-Fa-f]{6}$", str(hex_val).strip()):
                tmap[str(sname)] = str(hex_val).strip().upper()
            else:
                raise ValueError(f"Invalid tint hex `{hex_val}` for slot `{sname}`")
        existing["slot_tints"] = tmap

    if isinstance(slot_visibility, dict):
        for s in existing.get("slots", []):
            if s["slot"] in slot_visibility:
                s["visible"] = bool(slot_visibility[s["slot"]])

    bone_overrides_changed = False
    if isinstance(bone_overrides, dict):
        bmap = dict(existing.get("bone_overrides") or {})
        for bid, xy in bone_overrides.items():
            bid_clean = validate_safe_id(bid, "bone_id")
            if xy is None:
                bmap.pop(bid_clean, None)
                bone_overrides_changed = True
                continue
            if not isinstance(xy, (list, tuple)) or len(xy) < 2:
                raise ValueError(f"bone_overrides[{bid_clean!r}] must be [x, y]")
            nx, ny = float(xy[0]), float(xy[1])
            if not (math.isfinite(nx) and math.isfinite(ny)):
                raise ValueError(f"bone_overrides[{bid_clean!r}] coordinates must be finite")
            bmap[bid_clean] = [round(max(0.01, min(0.99, nx)), 4), round(max(0.01, min(0.99, ny)), 4)]
            bone_overrides_changed = True
        existing["bone_overrides"] = bmap

    if isinstance(pivot_overrides, dict):
        pmap = dict(existing.get("pivot_overrides") or {})
        for sname, piv in pivot_overrides.items():
            s_clean = validate_safe_id(sname, "slot")
            if piv is None:
                pmap.pop(s_clean, None)
                continue
            if not isinstance(piv, dict):
                raise ValueError(f"pivot_overrides[{s_clean!r}] must be an object")
            cur = dict(pmap.get(s_clean) or {})
            for fld in ("pivot_x", "pivot_y", "offset_x", "offset_y"):
                if fld in piv and piv[fld] is not None:
                    fval = float(piv[fld])
                    if not math.isfinite(fval):
                        raise ValueError(f"pivot_overrides[{s_clean!r}].{fld} must be finite")
                    cur[fld] = round(fval, 4)
            pmap[s_clean] = cur
        existing["pivot_overrides"] = pmap

    if isinstance(dopesheet_overrides, dict):
        norm_ds = _normalize_dopesheet_overrides(dopesheet_overrides)
        prev_ds = existing.get("dopesheet_overrides") if isinstance(existing.get("dopesheet_overrides"), dict) else {}
        merged_clips = dict(prev_ds.get("clips") or {})
        merged_clips.update(norm_ds.get("clips") or {})
        existing["dopesheet_overrides"] = {
            "bone_rot": norm_ds["bone_rot"] if ("bone_rot" in dopesheet_overrides or "boneRot" in dopesheet_overrides) else dict(prev_ds.get("bone_rot") or {}),
            "bone_scale": norm_ds["bone_scale"] if ("bone_scale" in dopesheet_overrides or "boneScale" in dopesheet_overrides) else dict(prev_ds.get("bone_scale") or {}),
            "clips": merged_clips,
        }

    if bone_overrides_changed:
        cdir = safe_mod_char_dir(mod_root, char_id)
        sh_rel = str(existing.get("skinned_hero_file") or "")
        if sh_rel and (cdir / sh_rel).is_file():
            rig_id_str = str(existing.get("rig_id") or "humanoid_standard")
            rig_obj = (
                animation_rig.get_rig(rigs_root, rig_id_str)
                if rigs_root is not None
                else copy.deepcopy(animation_rig.BUILTIN_RIGS.get(rig_id_str))
            )
            if rig_obj is not None:
                with Image.open(cdir / sh_rel) as shim:
                    mesh_data, _ = skinned_mesh.build_geodesic_skinned_mesh(
                        shim,
                        rig_obj,
                        bone_overrides=existing.get("bone_overrides"),
                        pixel_crisp=bool(existing.get("pixel_crisp", False)),
                        already_canonical=True,
                    )
                if mesh_data.get("triangles"):
                    sm_rel = str(existing.get("skinned_mesh_file") or "skinned_mesh.json")
                    _write_json_atomic(cdir / sm_rel, mesh_data)
                    existing["skinned_mesh_file"] = sm_rel

    return save_modular_character_raw(mod_root, existing)


def add_slot_variant(
    mod_root: Path,
    roots: dict[str, Path],
    *,
    char_id: str,
    slot: str,
    variant_id: str,
    label: str = "",
    png_b64: str | None = None,
    source_target: dict[str, Any] | None = None,
    scale: float = 1.0,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    equip_now: bool = True,
    source_kind: str | None = None,
) -> dict[str, Any]:
    """Attach a custom PNG or studio asset as a swappable equipment variant on a slot."""
    existing = get_modular_character(mod_root, char_id)
    if existing is None:
        raise FileNotFoundError(f"Unknown modular character: {char_id}")
    sname = validate_safe_id(slot, "slot")
    vid = validate_safe_id(variant_id, "variant_id")
    if vid == "none":
        raise ValueError("variant_id cannot be 'none'")

    s_obj = next((s for s in existing.get("slots", []) if s["slot"] == sname), None)
    if s_obj is None:
        raise ValueError(f"Unknown slot `{sname}` on character `{char_id}`")

    if png_b64 and str(png_b64).strip():
        raw = str(png_b64).strip()
        if raw.startswith("data:") and "," in raw:
            raw = raw.split(",", 1)[1]
        im = Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGBA")
        src_kind = str(source_kind or "uploaded_part").strip() or "uploaded_part"
    elif isinstance(source_target, dict) and source_target.get("target_type"):
        ctx = refinement._resolve_target_context(roots, source_target)
        _, frames = refinement._load_working_source_frames(ctx)
        im = frames[0].convert("RGBA")
        src_kind = str(source_kind or f"studio_{ctx['target_type']}").strip() or f"studio_{ctx['target_type']}"
    else:
        raise ValueError("Provide either png_b64 or source_target")

    # Crop tightly and fit cleanly inside high-res socket resolution while preserving socket-relative screen scaling
    arr = np.asarray(im, dtype=np.uint8)
    ys, xs = np.where(arr[:, :, 3] > 16)
    if ys.size > 0 and xs.size > 0:
        im = im.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    max_edge = max(256, int(existing.get("cell_size") or 256))
    im.thumbnail((max_edge, max_edge), Image.Resampling.NEAREST if existing.get("pixel_crisp") else Image.Resampling.LANCZOS)

    cdir = safe_mod_char_dir(mod_root, char_id)
    rel = f"parts/{sname}/{vid}.png"
    _save_png_atomic(im, cdir / rel)

    s_low = sname.lower()
    if s_low in {"weapon", "offhand", "tool", "shield", "staff", "sword"}:
        pv_x, pv_y = round(im.width * 0.5, 2), round(im.height * 0.78, 2)
    elif s_low in {"helmet", "hat", "headgear", "crown", "hair"}:
        pv_x, pv_y = round(im.width * 0.5, 2), round(im.height * 0.72, 2)
    elif s_low in {"boots", "feet", "greaves"}:
        pv_x, pv_y = round(im.width * 0.5, 2), round(im.height * 0.25, 2)
    elif s_low in {"cape_back", "cape", "wings", "cloak", "back"}:
        pv_x, pv_y = round(im.width * 0.5, 2), round(im.height * 0.18, 2)
    else:
        pv_x, pv_y = round(im.width * 0.5, 2), round(im.height * 0.5, 2)
    max_dim = max(im.width, im.height)
    eff_ref_canvas = round(PARTS_REF_CANVAS * (max_dim / 96.0), 2) if max_dim > 96 else PARTS_REF_CANVAS

    vlist = [v for v in s_obj.get("variants", []) if v.get("variant_id") != vid]
    vlist.append({
        "variant_id": vid,
        "label": str(label or vid).strip(),
        "file": rel,
        "bone_id": s_obj["bone_id"],
        "pivot_x": pv_x,
        "pivot_y": pv_y,
        "ref_canvas": eff_ref_canvas,
        "offset_x": round(float(offset_x), 4),
        "offset_y": round(float(offset_y), 4),
        "scale": round(max(0.2, min(3.0, float(scale))), 3),
        "source_kind": src_kind,
    })
    s_obj["variants"] = vlist
    if equip_now:
        s_obj["equipped"] = vid
        act_lo = str(existing.get("active_loadout") or "default")
        loadouts = dict(existing.get("loadouts") or {})
        lo_map = dict(loadouts.get(act_lo) or {})
        lo_map[sname] = vid
        loadouts[act_lo] = lo_map
        existing["loadouts"] = loadouts

    return save_modular_character_raw(mod_root, existing)


def import_sprite_as_heuristic_layers(
    mod_root: Path,
    rigs_root: Path,
    *,
    char_name: str,
    sprite_im: Image.Image,
    rig_id: str = "humanoid_standard",
    project_id: str = "",
) -> dict[str, Any]:
    """Slice a flat RGBA sprite by vertical/horizontal anatomy bands into heuristic modular slot PNGs."""
    created = create_modular_character(
        mod_root,
        rigs_root,
        name=char_name,
        rig_id=rig_id,
        project_id=project_id,
        render_default_clips=False,
    )
    cid = created["id"]
    cdir = safe_mod_char_dir(mod_root, cid)
    rig = animation_rig.get_rig(rigs_root, rig_id)
    if rig is None:
        return created
    apply_sprite_heuristic_layers(
        cdir,
        created,
        rig,
        sprite_im,
        variant_id="heuristic_import",
        variant_label="Heuristic Split",
    )
    save_modular_character_raw(mod_root, created)
    return render_modular_clips(
        mod_root,
        rigs_root,
        cid,
        actions=["idle", "walk", "attack"],
        transitions=["attack_to_idle"],
        directions=["e", "w"],
    )


# --- Clip Rendering & Quality Assurance ---


def _pack_gif(frames: list[Image.Image], fps: int, loop: bool, dest: Path) -> None:
    gif_frames: list[Image.Image] = []
    for fr in frames:
        bg = Image.new("RGBA", fr.size, (27, 30, 36, 255))
        bg.alpha_composite(fr)
        gif_frames.append(bg.convert("P", palette=Image.Palette.ADAPTIVE))
    if gif_frames:
        gif_frames[0].save(
            dest,
            save_all=True,
            append_images=gif_frames[1:] if len(gif_frames) > 1 else [],
            duration=max(30, int(round(1000.0 / max(1, int(fps))))),
            loop=0 if loop else 1,
        )


def render_modular_clips(
    mod_root: Path,
    rigs_root: Path,
    char_id: str,
    *,
    actions: list[str] | None = None,
    transitions: list[str] | None = None,
    directions: list[str] | None = None,
    loadout: str | None = None,
    fps: int = 12,
    frame_count: int = 8,
    pixel_crisp: bool | None = None,
    style_palette_ops: dict[str, Any] | None = None,
    outline_ops: dict[str, Any] | None = None,
    show_skeleton: bool = False,
) -> dict[str, Any]:
    char_data = get_modular_character(mod_root, char_id)
    if char_data is None:
        raise FileNotFoundError(f"Unknown modular character: {char_id}")
    rig = animation_rig.get_rig(rigs_root, str(char_data["rig_id"]))
    if rig is None:
        raise ValueError(f"Unknown rig: {char_data['rig_id']}")

    cdir = safe_mod_char_dir(mod_root, char_id)
    clips_dir = cdir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    csz = int(char_data.get("cell_size") or 256)
    fps_val = max(4, min(30, int(fps)))
    fcount = max(4, min(16, int(frame_count)))
    px_crisp = bool(char_data.get("pixel_crisp", False)) if pixel_crisp is None else bool(pixel_crisp)
    lo_name = str(loadout or char_data.get("active_loadout") or "default").strip()
    if lo_name in (char_data.get("loadouts") or {}):
        char_data = update_modular_character(mod_root, char_id=char_id, loadout=lo_name)

    acts = [str(a).strip().lower() for a in (actions if actions is not None else ["idle", "walk", "attack", "jump"]) if str(a).strip()]
    trans = [str(tr).strip().lower() for tr in (transitions if transitions is not None else ["attack_to_idle", "walk_to_idle"]) if str(tr).strip()]
    dirs = [str(d).strip().lower() for d in (directions if directions is not None else ["e", "s", "w"]) if str(d).strip()]
    all_seq_names = list(dict.fromkeys(acts + trans))

    clip_records: list[dict[str, Any]] = []
    contact_rows: list[list[Image.Image]] = []
    part_cache: dict[tuple[str, str, bool], Image.Image] = {}

    for seq in all_seq_names:
        is_trans = "_to_" in seq
        loop = (seq in ("idle", "walk", "run")) and not is_trans
        seq_frames = max(4, fcount // 2) if is_trans else fcount
        cols = 4 if seq_frames >= 4 else seq_frames
        rows = int(math.ceil(seq_frames / float(cols)))

        for d in dirs:
            cname = f"{lo_name}_{seq}_{d}"
            frames_rendered: list[Image.Image] = []
            sheet = Image.new("RGBA", (cols * csz, rows * csz), (0, 0, 0, 0))
            frames_meta: list[dict[str, Any]] = []

            for i in range(seq_frames):
                t_val = i / float(seq_frames) if loop else (i / max(1.0, float(seq_frames - 1)))
                fr_im = render_modular_frame(
                    cdir,
                    char_data,
                    rig,
                    action=seq,
                    t=t_val,
                    direction=d,
                    loadout=lo_name,
                    cell_size=csz,
                    pixel_crisp=px_crisp,
                    style_palette_ops=style_palette_ops,
                    outline_ops=outline_ops,
                    show_skeleton=show_skeleton,
                    _part_cache=part_cache,
                )
                frames_rendered.append(fr_im)
                col_i, row_i = i % cols, i // cols
                sheet.alpha_composite(fr_im, (col_i * csz, row_i * csz))
                frames_meta.append({"index": i, "x": col_i * csz, "y": row_i * csz, "w": csz, "h": csz})

            sheet_name = f"{cname}_sheet.png"
            gif_name = f"{cname}_preview.gif"
            json_name = f"{cname}_animation.json"
            _save_png_atomic(sheet, clips_dir / sheet_name)
            _pack_gif(frames_rendered, fps_val, loop, clips_dir / gif_name)
            _write_json_atomic(clips_dir / json_name, {
                "formatVersion": 1,
                "name": cname,
                "loadout": lo_name,
                "action": seq,
                "direction": d,
                "isTransition": is_trans,
                "spriteSheet": sheet_name,
                "previewGif": gif_name,
                "cellWidth": csz,
                "cellHeight": csz,
                "columns": cols,
                "rows": rows,
                "frameCount": seq_frames,
                "fps": fps_val,
                "loop": loop,
                "anchor": "bottom-center",
                "frames": frames_meta,
            })
            clip_records.append({
                "clip_name": cname,
                "action": seq,
                "direction": d,
                "loadout": lo_name,
                "is_transition": is_trans,
                "sheet_file": f"clips/{sheet_name}",
                "gif_file": f"clips/{gif_name}",
                "anim_json_file": f"clips/{json_name}",
                "frame_count": seq_frames,
                "fps": fps_val,
                "loop": loop,
                "cell_width": csz,
                "cell_height": csz,
            })
            if d == dirs[0]:
                contact_rows.append(frames_rendered[:min(4, len(frames_rendered))])

    # Contact preview strip comparing actions + transitions side by side
    contact_rel = f"clips/{lo_name}_contact.png"
    if contact_rows:
        n_cols = max(len(r) for r in contact_rows)
        n_rows = len(contact_rows)
        c_im = Image.new("RGBA", (n_cols * csz, n_rows * csz), (27, 30, 36, 255))
        for r_idx, frs in enumerate(contact_rows):
            for c_idx, fr in enumerate(frs):
                c_im.alpha_composite(fr, (c_idx * csz, r_idx * csz))
        _save_png_atomic(c_im, cdir / contact_rel)
        char_data["contact_sheet_file"] = contact_rel

    char_data["fps"] = fps_val
    char_data["clips"] = clip_records
    char_data["active_loadout"] = lo_name
    run_modular_character_qa(cdir, char_data, rig=rig)
    return save_modular_character_raw(mod_root, char_data)


def _max_opaque_run(mask_1d: np.ndarray) -> int:
    best = 0
    cur = 0
    for val in mask_1d:
        if bool(val):
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def _max_detached_island_gap_px(alpha_2d: np.ndarray, *, min_area: int = 32) -> float:
    fg = alpha_2d > 20
    labeled, n_comp = ndimage.label(fg)
    if n_comp < 2:
        return 0.0
    counts = np.bincount(labeled.ravel())
    major = [(int(cid), int(counts[cid])) for cid in range(1, n_comp + 1) if counts[cid] >= min_area]
    if len(major) < 2:
        return 0.0
    major.sort(key=lambda r: r[1], reverse=True)
    main_id = major[0][0]
    edt = ndimage.distance_transform_edt(~(labeled == main_id))
    max_gap = 0.0
    for cid, _ in major[1:]:
        g = float(np.min(edt[labeled == cid]))
        if g > max_gap:
            max_gap = g
    return round(max_gap, 2)


def run_modular_character_qa(
    cdir: Path,
    char_data: dict[str, Any],
    *,
    rig: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate slot/bone integrity, structural cohesion (seams, detached limbs, rest alignment), and motion curves."""
    flags: list[str] = []
    score = 100
    bone_ids = {b["id"] for b in (rig.get("bones") or [])} if rig else None

    bound_ok = 0
    for s in char_data.get("slots", []):
        if bone_ids is not None and s.get("bone_id") not in bone_ids:
            flags.append(f"invalid_slot_bone_{s.get('slot')}")
            score -= 15
        else:
            bound_ok += 1

    clips = char_data.get("clips") or []
    clip_metrics: dict[str, Any] = {}
    empty_clips: list[str] = []
    frozen_clips: list[str] = []
    seam_issues: list[str] = []
    sampled_frames_for_structural: list[tuple[str, str, int, np.ndarray]] = []
    idle_rest_frame: np.ndarray | None = None

    for c in clips:
        cname = str(c.get("clip_name") or "")
        act = str(c.get("action") or "")
        sp = (cdir / str(c.get("sheet_file") or "")).resolve()
        jp = (cdir / str(c.get("anim_json_file") or "")).resolve()
        if not sp.is_file() or not jp.is_file():
            flags.append(f"missing_clip_{cname}")
            score -= 10
            continue
        aj = json.loads(jp.read_text(encoding="utf-8"))
        fr_list = aj.get("frames") or []
        with Image.open(sp) as sim:
            arr = np.asarray(sim.convert("RGBA"), dtype=np.float32)
        frames = [arr[int(f["y"]):int(f["y"]) + int(f["h"]), int(f["x"]):int(f["x"]) + int(f["w"])] for f in fr_list]
        if not frames or any((fr[:, :, 3] > 20).sum() < 16 for fr in frames):
            empty_clips.append(cname)
            continue
        if idle_rest_frame is None and act == "idle":
            idle_rest_frame = frames[0]
        elif idle_rest_frame is None:
            idle_rest_frame = frames[0]
        for idx_s in sorted({0, len(frames) // 2}):
            sampled_frames_for_structural.append((cname, act, idx_s, frames[idx_s]))

        deltas = [float(np.abs(frames[i][:, :, 3] - frames[i - 1][:, :, 3]).mean()) for i in range(1, len(frames))]
        mean_delta = round(sum(deltas) / max(1, len(deltas)), 2) if deltas else 0.0
        seam_delta = round(float(np.abs(frames[-1][:, :, 3] - frames[0][:, :, 3]).mean()), 2) if len(frames) >= 2 else 0.0
        clip_metrics[cname] = {"mean_alpha_delta": mean_delta, "seam_alpha_delta": seam_delta}
        if act != "idle" and mean_delta < 0.35:
            frozen_clips.append(cname)
        if c.get("loop") and len(frames) >= 4 and seam_delta > max(12.0, mean_delta * 3.5):
            seam_issues.append(cname)

    if empty_clips:
        flags.append("empty_modular_frame")
        score -= 25
    if frozen_clips:
        flags.append("frozen_modular_clip")
        score -= 15
    if seam_issues:
        flags.append("modular_loop_seam_mismatch")
        score -= 10

    lo_name = str(char_data.get("active_loadout") or "default").strip()
    loadouts = char_data.get("loadouts") or {}
    active_map = dict(loadouts.get(lo_name) or next(iter(loadouts.values()), {}))
    active_source_kinds: list[str] = []
    active_heuristic_variants: list[tuple[str, dict[str, Any]]] = []
    for s in char_data.get("slots", []):
        if s.get("visible", True) is False:
            continue
        sname = str(s.get("slot") or "")
        eq = str(active_map.get(sname) or s.get("equipped") or "")
        if not eq or eq == "none":
            continue
        var = next((v for v in (s.get("variants") or []) if str(v.get("variant_id")) == eq), None)
        if var:
            sk = str(var.get("source_kind") or "starter_layered")
            active_source_kinds.append(sk)
            if sk == "heuristic_split":
                active_heuristic_variants.append((sname, var))

    skinned_mesh_rel = str(char_data.get("skinned_mesh_file") or "").strip()
    skinned_hero_rel = str(char_data.get("skinned_hero_file") or "").strip()
    has_valid_skinned_mesh = bool(
        skinned_mesh_rel
        and skinned_hero_rel
        and (cdir / skinned_mesh_rel).is_file()
        and (cdir / skinned_hero_rel).is_file()
    )
    uses_geodesic_skin = bool(active_heuristic_variants) and has_valid_skinned_mesh

    uses_placeholder_geometry = bool(active_source_kinds) and all(
        sk.startswith("starter") or sk.startswith("procedural")
        for sk in active_source_kinds
    )
    has_placeholder_slot = any(
        sk.startswith("starter") or sk.startswith("procedural")
        for sk in active_source_kinds
    )
    has_painted_slot = any(
        not (sk.startswith("starter") or sk.startswith("procedural"))
        for sk in active_source_kinds
    )

    structural_metrics: dict[str, Any] = {
        "exposed_seam_slots": [],
        "max_detached_island_gap_px": 0.0,
        "rest_pose_iou": None,
        "mixed_slots": False,
    }

    # Gate 1: exposed_slice_seam (-35) — catches legacy unskinned flat guillotine crops with hard razor edges
    if active_heuristic_variants and not uses_geodesic_skin:
        exposed_slots: list[str] = []
        for sname, var in active_heuristic_variants:
            pfile = (cdir / str(var.get("file") or "")).resolve()
            if not pfile.is_file():
                continue
            with Image.open(pfile) as pim:
                p_alpha = np.asarray(pim.convert("RGBA"), dtype=np.uint8)[:, :, 3] > 20
            if p_alpha.shape[0] < 4 or p_alpha.shape[1] < 4:
                continue
            edges = (
                p_alpha[0, :],
                p_alpha[-1, :],
                p_alpha[:, 0],
                p_alpha[:, -1],
            )
            for edge in edges:
                run = _max_opaque_run(edge)
                if run >= 14 and (run / max(1.0, float(edge.size))) >= 0.50:
                    exposed_slots.append(sname)
                    break
        if exposed_slots:
            structural_metrics["exposed_seam_slots"] = exposed_slots
            flags.append("exposed_slice_seam")
            score -= 35

    # Gate 2: detached_limb_island (-30) — catches fragmented body/limb islands drifted >= 6 px apart
    baseline_gap = 0.0
    if has_valid_skinned_mesh:
        with Image.open(cdir / skinned_hero_rel) as shim:
            sh_alpha = np.asarray(shim.convert("RGBA"), dtype=np.uint8)[:, :, 3]
        baseline_gap = _max_detached_island_gap_px(sh_alpha)

    max_frame_gap = 0.0
    detached_clips: list[str] = []
    if not uses_placeholder_geometry:
        for cname, _act, _fidx, fr in sampled_frames_for_structural:
            g = _max_detached_island_gap_px(fr[:, :, 3])
            if g > max_frame_gap:
                max_frame_gap = g
            if g >= 6.0 and g > (baseline_gap + 3.0):
                if cname not in detached_clips:
                    detached_clips.append(cname)
        structural_metrics["max_detached_island_gap_px"] = max_frame_gap
        if detached_clips:
            flags.append("detached_limb_island")
            score -= 30

    # Gate 3: rest_pose_misalignment (-25) — idle frame 0 silhouette must match canonical hero sprite (IoU >= 0.65)
    if uses_geodesic_skin and idle_rest_frame is not None:
        csz = int(idle_rest_frame.shape[0])
        with Image.open(cdir / skinned_hero_rel) as shim:
            canon_resized = skinned_mesh._premultiplied_resize(
                shim.convert("RGBA"),
                (csz, csz),
                pixel_crisp=bool(char_data.get("pixel_crisp", False)),
            )
        canon_fg = np.asarray(canon_resized, dtype=np.uint8)[:, :, 3] > 20
        idle_fg = idle_rest_frame[:, :, 3] > 20
        inter = int(np.count_nonzero(canon_fg & idle_fg))
        union = int(np.count_nonzero(canon_fg | idle_fg))
        rest_iou = round(inter / max(1, union), 4)
        structural_metrics["rest_pose_iou"] = rest_iou
        if rest_iou < 0.65:
            flags.append("rest_pose_misalignment")
            score -= 25

    # Gate 4: mixed_placeholder_and_painted_slots (-25)
    if has_placeholder_slot and has_painted_slot:
        structural_metrics["mixed_slots"] = True
        flags.append("mixed_placeholder_and_painted_slots")
        score -= 25

    art_source = "starter_placeholder" if uses_placeholder_geometry else str(char_data.get("art_source") or "hero_sprite")
    if uses_placeholder_geometry:
        flags.append("placeholder_starter_geometry")
        score = min(score, 65)

    deform_mode = "geodesic_skinned_mesh" if uses_geodesic_skin else str(char_data.get("deform_mode") or "segmented_fk")
    char_data["deform_mode"] = deform_mode

    score = max(0, min(100, score))
    grade = "A" if score >= 90 else ("B" if score >= 75 else ("C" if score >= 60 else "D"))
    char_data["qa_summary"] = {
        "checked_at": _now_iso(),
        "avg_score": score,
        "grade": grade,
        "art_source": art_source,
        "deform_mode": deform_mode,
        "uses_placeholder_geometry": uses_placeholder_geometry,
        "slots_bound": bound_ok,
        "clips_checked": len(clips),
        "empty_clips": empty_clips,
        "frozen_clips": frozen_clips,
        "seam_issues": seam_issues,
        "clip_metrics": clip_metrics,
        "structural_metrics": structural_metrics,
        "flagged_count": len(flags),
        "flags": flags,
        "human_review_required": True,
    }
    return char_data


def update_modular_review(
    mod_root: Path,
    char_id: str,
    *,
    state: str,
    note: str = "",
    updated_by: str = "user",
) -> dict[str, Any]:
    existing = get_modular_character(mod_root, char_id)
    if existing is None:
        raise FileNotFoundError(f"Unknown modular character: {char_id}")
    st = str(state or "").strip().lower()
    if st not in VALID_REVIEW_STATES:
        raise ValueError(f"Invalid review state: {state!r}")
    actor = str(updated_by or "user").strip()[:48]
    existing["review_state"] = st
    existing["review_note"] = str(note or "").strip()
    existing["review_updated_by"] = actor
    existing["review_updated_at"] = _now_iso()
    existing["approval_source"] = "human" if actor in ("user", "human") else "agent"
    return save_modular_character_raw(mod_root, existing)
