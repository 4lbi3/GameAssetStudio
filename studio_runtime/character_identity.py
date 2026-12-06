#!/usr/bin/env python3
"""Character Identity Specification persistence, color-signature extraction, and prompt locking."""
from __future__ import annotations

import colorsys
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_-]+")
DEFAULT_MATTE_NEGATIVES = (
    "cropped feet, cropped tail, cropped wings, cropped weapon, ground plane, cast shadow, "
    "text, watermark, multiple creatures, two characters, multiple figures, standing opponent, "
    "second person, duplicate character, crowd, different color palette, "
    "topless, bare chest, exposed chest"
)


def sanitize_character_id(raw: str, fallback: str = "character") -> str:
    slug = SAFE_NAME_RE.sub("_", str(raw or "").strip().lower()).strip("_")
    return slug[:48] if slug else fallback


def _clean_str_list(items: Any) -> list[str]:
    if isinstance(items, str):
        raw_iter = [part.strip() for part in re.split(r"[,;\n]+", items)]
    elif isinstance(items, (list, tuple)):
        raw_iter = [str(x or "").strip() for x in items]
    else:
        return []
    out: list[str] = []
    for s in raw_iter:
        if s and s not in out:
            out.append(s)
    return out


def extract_hero_color_signature(png_path: Path) -> dict[str, Any]:
    """Extract foreground coverage, OKLab-clustered dominant RGB tones, and vibrant accent bins."""
    with Image.open(png_path) as im:
        arr = np.asarray(im.convert("RGBA"), dtype=np.uint8)

    fg_mask = arr[:, :, 3] > 24
    fg_count = int(fg_mask.sum())
    if fg_count < 16:
        return {"foreground_pct": 0.0, "dominant_rgb": [], "accent_bins": [], "accent_frac": 0.0}

    pts = arr[:, :, :3][fg_mask]
    bins = (
        ((pts[:, 0].astype(np.int32) >> 5) << 6)
        | ((pts[:, 1].astype(np.int32) >> 5) << 3)
        | (pts[:, 2].astype(np.int32) >> 5)
    )

    opaque = arr[:, :, 3] >= 220
    eroded = ndimage.binary_erosion(opaque, iterations=2)
    dom_mask = eroded if int(eroded.sum()) >= 32 else fg_mask
    dom_pts_all = arr[:, :, :3][dom_mask]

    luma = (
        0.299 * dom_pts_all[:, 0].astype(np.float32)
        + 0.587 * dom_pts_all[:, 1].astype(np.float32)
        + 0.114 * dom_pts_all[:, 2].astype(np.float32)
    )
    non_ink = (dom_pts_all.max(axis=1) >= 38) & (luma >= 32.0)
    use_non_ink = int(non_ink.sum()) >= max(16, int(round(len(dom_pts_all) * 0.15)))
    dom_pts = dom_pts_all[non_ink] if use_non_ink else dom_pts_all

    dominant_rgb: list[list[int]] = []
    if len(dom_pts) > 0:
        try:
            from studio_runtime.pixel_editor import oklab_to_srgb, srgb_to_oklab  # noqa: PLC0415
        except ImportError:
            from pixel_editor import oklab_to_srgb, srgb_to_oklab  # type: ignore[no-redef]

        step = max(1, len(dom_pts) // 8000)
        sample_rgb = dom_pts[::step][:8000]
        uniq_rgb = np.unique(sample_rgb, axis=0)
        k = min(6, len(uniq_rgb))
        if k == len(uniq_rgb):
            # Exact unique counts when very few colors
            packed = (
                (sample_rgb[:, 0].astype(np.int32) << 16)
                | (sample_rgb[:, 1].astype(np.int32) << 8)
                | sample_rgb[:, 2].astype(np.int32)
            )
            u_vals, u_cnt = np.unique(packed, return_counts=True)
            order = np.argsort(-u_cnt)
            for v in u_vals[order][:6]:
                dominant_rgb.append([(int(v) >> 16) & 255, (int(v) >> 8) & 255, int(v) & 255])
        else:
            sample_lab = srgb_to_oklab(sample_rgb.astype(np.float32))
            chroma_sq = sample_lab[:, 1] ** 2 + sample_lab[:, 2] ** 2 + 0.05 * sample_lab[:, 0]
            first_idx = int(np.argmax(chroma_sq))
            centroids = [sample_lab[first_idx].copy()]
            min_d2 = np.sum((sample_lab - centroids[0][None, :]) ** 2, axis=1)
            for _ in range(1, k):
                nxt_idx = int(np.argmax(min_d2))
                c = sample_lab[nxt_idx].copy()
                centroids.append(c)
                d2 = np.sum((sample_lab - c[None, :]) ** 2, axis=1)
                min_d2 = np.minimum(min_d2, d2)
            c_arr = np.stack(centroids, axis=0)
            labels = np.zeros(len(sample_lab), dtype=np.int32)
            for _ in range(8):
                dists = np.sum((sample_lab[:, None, :] - c_arr[None, :, :]) ** 2, axis=2)
                labels = np.argmin(dists, axis=1)
                for ci_idx in range(k):
                    sel = labels == ci_idx
                    if int(sel.sum()) > 0:
                        c_arr[ci_idx] = sample_lab[sel].mean(axis=0)
            pop = np.bincount(labels, minlength=k)
            order = np.argsort(-pop)
            c_sorted = c_arr[order]
            pop_sorted = pop[order]
            rgb_sorted = np.clip(np.rint(oklab_to_srgb(c_sorted)), 0, 255).astype(int)
            for idx_c, cnt_c in enumerate(pop_sorted.tolist()):
                if cnt_c > 0:
                    dominant_rgb.append(rgb_sorted[idx_c].tolist())

    # Identify vibrant accent pixels (e.g., glowing runes, amber halberd/horn, lightning tail, magma cracks)
    r_f = pts[:, 0].astype(np.float32) / 255.0
    g_f = pts[:, 1].astype(np.float32) / 255.0
    b_f = pts[:, 2].astype(np.float32) / 255.0
    cmax = np.maximum(np.maximum(r_f, g_f), b_f)
    cmin = np.minimum(np.minimum(r_f, g_f), b_f)
    delta = cmax - cmin
    sat = np.where(cmax > 1e-5, delta / np.maximum(cmax, 1e-5), 0.0)
    accent_mask = (sat > 0.42) & (cmax > 0.35)
    accent_frac = round(float(accent_mask.sum()) / fg_count, 4)

    accent_bins: list[int] = []
    if int(accent_mask.sum()) > 0:
        abins = bins[accent_mask]
        acounts = np.bincount(abins, minlength=512)
        min_px = max(12, int(round(fg_count * 0.01)))
        for b in np.argsort(acounts)[::-1]:
            if acounts[b] < min_px:
                break
            accent_bins.append(int(b))
            if len(accent_bins) >= 12:
                break

    return {
        "foreground_pct": round(fg_count / max(1, fg_mask.size) * 100.0, 2),
        "dominant_rgb": dominant_rgb,
        "accent_bins": accent_bins,
        "accent_frac": accent_frac,
    }


def compute_foreground_mask(im: Image.Image) -> np.ndarray:
    """Extract foreground mask from RGBA transparency or #1B1E24 matte fallback."""
    rgba = im.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8)
    alpha = arr[:, :, 3]
    if int((alpha <= 24).sum()) > int(alpha.size * 0.05):
        return alpha > 24
    # Opaque matte RGB fallback (#1B1E24 = 27, 30, 36)
    matte = np.array([27, 30, 36], dtype=np.int16)
    dist = np.abs(arr[:, :, :3].astype(np.int16) - matte).max(axis=2)
    return dist > 14


def compute_pose_change_vs_ref(pose_path: Path, ref_path: Path) -> dict[str, float]:
    """Compare aligned canvas silhouette IoU and foreground RGB delta between a pose and hero ref."""
    size = (256, 256)
    with Image.open(pose_path) as pim:
        p_resized = pim.convert("RGBA").resize(size, Image.Resampling.BILINEAR)
    with Image.open(ref_path) as rim:
        r_resized = rim.convert("RGBA").resize(size, Image.Resampling.BILINEAR)

    p_fg = compute_foreground_mask(p_resized)
    r_fg = compute_foreground_mask(r_resized)
    union = p_fg | r_fg
    inter = p_fg & r_fg
    iou = round(float(inter.sum()) / max(1, int(union.sum())), 4)

    p_arr = np.asarray(p_resized, dtype=np.float32)[:, :, :3]
    r_arr = np.asarray(r_resized, dtype=np.float32)[:, :, :3]
    if union.any():
        mad = round(float(np.abs(p_arr[union] - r_arr[union]).mean()), 2)
    else:
        mad = 0.0

    # Also measure bounding-box center shift and aspect change as pose-delta cues
    def _bbox_info(fg: np.ndarray) -> tuple[float, float, float]:
        ys, xs = np.where(fg)
        if not len(xs):
            return 0.5, 0.5, 1.0
        w = float(xs.max() - xs.min() + 1)
        h = float(ys.max() - ys.min() + 1)
        return float(xs.mean() / 256.0), float(ys.mean() / 256.0), w / max(1.0, h)

    px, py, pa = _bbox_info(p_fg)
    rx, ry, ra = _bbox_info(r_fg)
    bbox_shift = round(float(np.hypot(px - rx, py - ry)), 4)
    aspect_delta = round(abs(pa - ra), 4)

    ys_p, xs_p = np.where(p_fg)
    if xs_p.size >= 8:
        sub_fg = p_fg[int(ys_p.min()):int(ys_p.max()) + 1, int(xs_p.min()):int(xs_p.max()) + 1]
        flipped_sub = sub_fg[:, ::-1]
        u_sym = int((sub_fg | flipped_sub).sum())
        front_bilateral_symmetry = round(float((sub_fg & flipped_sub).sum()) / max(1, u_sym), 4)
    else:
        front_bilateral_symmetry = 0.0

    return {
        "canvas_mask_iou": iou,
        "canvas_rgb_mad": mad,
        "bbox_shift": bbox_shift,
        "aspect_delta": aspect_delta,
        "front_bilateral_symmetry": front_bilateral_symmetry,
    }


_ASYMMETRIC_GEAR_TOKENS = (
    "shield",
    "halberd",
    "spear",
    "lance",
    "staff",
    "lantern",
    "sword",
    "axe",
    "mace",
    "hammer",
    "bow",
    "wand",
    "dagger",
    "eye patch",
    "eyepatch",
    "bandolier",
    "left hand",
    "right hand",
    "one-handed",
    "off-hand",
)


def detect_asymmetric_equipment(identity: dict[str, Any] | None) -> bool:
    """Return True when character traits or equipment describe handed/asymmetric gear."""
    if not isinstance(identity, dict):
        return False
    parts = [
        str(identity.get("display_name") or ""),
        " ".join(str(x) for x in _clean_str_list(identity.get("equipment"))),
        " ".join(str(x) for x in _clean_str_list(identity.get("anatomy_traits"))),
    ]
    blob = " ".join(parts).lower()
    return any(tok in blob for tok in _ASYMMETRIC_GEAR_TOKENS)


_HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")


def filter_palette_against_hero(
    palette: list[str],
    hero_png_path: Path | None,
    *,
    max_rgb_dist: float = 72.0,
    min_coverage: float = 0.005,
) -> list[str]:
    """Filter manual #RRGGBB hex entries that conflict strongly with the hero's actual pixels."""
    cleaned = [str(c).strip() for c in (palette or []) if str(c).strip()]
    if not cleaned or hero_png_path is None or not Path(hero_png_path).is_file():
        return cleaned
    try:
        with Image.open(hero_png_path) as im:
            rgba = im.convert("RGBA")
            if max(rgba.size) > 128:
                rgba.thumbnail((128, 128), Image.Resampling.NEAREST)
            arr = np.asarray(rgba, dtype=np.uint8)
        fg = arr[:, :, 3] > 24
        if int(fg.sum()) < 16:
            return cleaned
        pts = arr[:, :, :3][fg].astype(np.float32)
    except Exception:
        return cleaned

    kept: list[str] = []
    thresh_sq = float(max_rgb_dist) ** 2
    for token in cleaned:
        m = _HEX_COLOR_RE.match(token[:7])
        if not m:
            kept.append(token)
            continue
        hx = token[:7]
        target = np.array(
            [int(hx[1:3], 16), int(hx[3:5], 16), int(hx[5:7], 16)],
            dtype=np.float32,
        )
        d_sq = ((pts - target) ** 2).sum(axis=1)
        coverage = float((d_sq <= thresh_sq).mean())
        if coverage >= min_coverage:
            kept.append(token)
    return kept


_NON_HUMANOID_IDENTITY_RE = re.compile(
    r"\b(?:quadruped|four[- ]?legged|4[- ]?legged|feline|bobcat|lynx|panther|cougar|leopard|cheetah|"
    r"lion|tiger|cat|canine|wolf|wolves|fox|dog|hound|jackal|coyote|bear|ursine|"
    r"deer|stag|elk|horse|equine|stallion|pony|boar|bull|ram|goat|"
    r"dragon|drake|wyvern|wyrm|lizard|reptile|reptilian|tortoise|turtle|serpent|snake|"
    r"griffin|gryphon|phoenix|manticore|chimera|beast|monster|creature|animal|"
    r"spider|arachnid|scorpion|crab|crustacean|insect|beetle|mantis|wasp|moth|"
    r"frog|toad|amphibian|slime|ooze|tentacle|octopus|squid|shark|fish|leviathan|"
    r"dinosaur|raptor|rex|dino|bird|avian|hawk|eagle|owl|crow|raven)\b",
    re.IGNORECASE,
)

_HUMANOID_OVERRIDE_RE = re.compile(
    r"\b(?:humanoid|human|person|boy|girl|man|woman|trainer|ranger|knight|warrior|"
    r"fighter|mage|wizard|rogue|archer|paladin|monk|ninja|samurai|pirate|soldier|"
    r"elf|dwarf|orc|goblin|android|cyborg|mech[- ]?pilot|villager|merchant)\b",
    re.IGNORECASE,
)


def is_non_humanoid_identity(identity: dict[str, Any] | None, text_hint: str = "") -> bool:
    """Return True when the identity describes a quadruped/beast/monster rather than a bipedal humanoid."""
    parts: list[str] = [str(text_hint or "").strip()]
    if isinstance(identity, dict):
        parts.extend([
            str(identity.get("species_archetype") or ""),
            " ".join(str(x) for x in _clean_str_list(identity.get("anatomy_traits"))),
            str(identity.get("display_name") or ""),
        ])
    blob = " ".join(p for p in parts if p).strip()
    if not blob:
        return False
    arch_blob = str(identity.get("species_archetype") or "").strip() if isinstance(identity, dict) else ""
    if arch_blob and re.search(r"\b(?:quadruped|four[- ]?legged|4[- ]?legged|feline|canine|tortoise|turtle|drake|dragon|serpent|beast)\b", arch_blob, re.IGNORECASE):
        return True
    has_non_human = bool(_NON_HUMANOID_IDENTITY_RE.search(blob))
    if not has_non_human:
        return False
    # If explicitly humanoid AND NOT explicitly quadruped/four-legged, keep humanoid behavior.
    has_explicit_quad = bool(re.search(r"\b(?:quadruped|four[- ]?legged|4[- ]?legged|feral|on all fours)\b", blob, re.IGNORECASE))
    if has_explicit_quad:
        return True
    if _HUMANOID_OVERRIDE_RE.search(arch_blob or blob):
        return False
    return True


def _identity_lock_clauses(
    identity: dict[str, Any],
    hero_png_path: Path | None = None,
) -> tuple[str, str]:
    arch = str(identity.get("species_archetype") or "").strip()
    anatomy = _clean_str_list(identity.get("anatomy_traits"))
    equip = _clean_str_list(identity.get("equipment"))
    palette = filter_palette_against_hero(
        _clean_str_list(identity.get("color_palette")),
        hero_png_path,
    )
    neg_locks = _clean_str_list(identity.get("negative_locks"))
    non_human = is_non_humanoid_identity(identity)

    parts: list[str] = []
    if arch:
        parts.append(f"exact {arch} anatomy and proportions matching image1")
    if anatomy:
        parts.append("strictly preserve anatomical traits: " + "; ".join(anatomy))
    if equip:
        parts.append("must keep every carried item intact without dropping or swapping: " + "; ".join(equip))
    if palette:
        parts.append("preserve exact colors and markings: " + ", ".join(palette))
    if non_human:
        parts.append("strictly preserve exact fur, scales, shell, markings, silhouette traits, and color palette hues of image1")
    else:
        parts.append("strictly preserve exact colors, skin tone, and clothing hues of image1")
    lock_text = ", ".join(parts)

    neg_parts = [x for x in neg_locks]
    if equip and "missing weapon" not in ", ".join(neg_parts).lower():
        neg_parts.extend(["empty hands", "dropped weapon", "missing shield"])
    if non_human:
        neg_parts.extend([
            "humanoid mannequin",
            "wooden dummy",
            "crash-test dummy",
            "human body",
            "bipedal human",
            "werewolf",
            "underwear",
            "briefs",
            "pants",
            "human clothing",
        ])
        if not equip:
            neg_parts.extend(["sword", "spear", "lance", "blade", "axe", "polearm", "staff", "weapon in hand"])
    neg_text = ", ".join(neg_parts + [DEFAULT_MATTE_NEGATIVES]) if neg_parts else DEFAULT_MATTE_NEGATIVES
    return lock_text, neg_text


_ATTACK_ARCHETYPE_PHRASES: dict[str, str] = {
    "slash": "sweeping overhead two-handed or single-arm weapon slash arc, wide arm extension cleanly cutting forward",
    "thrust": "extended horizontal spear/lance/blade forward thrust lunge, rear leg planted and weapon tip jutting forward",
    "cast_spell": "raised arms and lifted staff/focus channeling an arcane spell cast, chest open and sleeves flared",
    "heavy_slam": "high-raised overhead weapon wind-up crushing downward slam lunge, torso coiled forward",
}

_BEAST_ATTACK_ARCHETYPE_PHRASES: dict[str, str] = {
    "slash": "ferocious low beast pouncing claw-swipe or fang lunge attack strictly facing right, forepaw/talons swiping forward with all natural limbs grounded or springing naturally",
    "thrust": "explosive forward creature charge, headbutt, horn-gore, or biting lunge strictly facing right, body stretched low forward in natural creature momentum",
    "cast_spell": "natural creature elemental breath, crest flare, or energy surge attack strictly facing right, head lifted and natural markings glowing without human tools",
    "heavy_slam": "rearing creature body slam or heavy paw/tail ground crush lunge strictly facing right, natural beast weight driving forward",
}


CHARACTER_KIT_POSES: tuple[str, ...] = (
    "front",
    "back",
    "attack_pose",
    "hurt_pose",
    "idle_stance",
    "guard_block",
    "punch_strike",
    "kick_strike",
    "special_windup",
    "monster_roar",
    "ko_knockdown",
)

AUTO_POSE_GUIDE_POSES: frozenset[str] = frozenset({
    "ko_knockdown",
    "punch_strike",
    "kick_strike",
    "guard_block",
    "hurt_pose",
})


def render_default_pose_guide(
    pose: str,
    out_path: Path,
    size: int = 512,
    *,
    style: str = "depth_mannequin",
) -> Path | None:
    """Render a pose guide PNG for fighting poses.

    - `style="depth_mannequin"` (default for soft Qwen-Edit reference): neutral grayscale volumetric mannequin on #1B1E24
      with zero colored sticks or grid lines (prevents Qwen-Edit painting orange guide lines as weapons/hooks).
    - `style="openpose"`: standard black-background COCO-18 OpenPose/DWpose skeleton for QwenImageDiffsynthControlnet.
    """
    role = str(pose or "").strip().lower()
    if role not in AUTO_POSE_GUIDE_POSES:
        return None
    try:
        from studio_runtime import pose_control as _pc  # noqa: PLC0415
    except ImportError:
        import pose_control as _pc  # type: ignore[no-redef]  # noqa: PLC0415

    mode = str(style or "depth_mannequin").strip().lower()
    if mode in ("openpose", "dwpose", "controlnet", "skeleton"):
        return _pc.render_openpose_skeleton(role, out_path, size=size)
    return _pc.render_monochrome_depth_mannequin(role, out_path, size=size)


_UPRIGHT_POSE_TERM_RE = re.compile(r"\b(?:upright|standing|erect)\b", re.IGNORECASE)


def _strip_upright_pose_terms(text: str) -> str:
    """Remove upright/standing cues from anatomy locks when generating horizontal knockdown poses."""
    cleaned = _UPRIGHT_POSE_TERM_RE.sub("", str(text or ""))
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\s*([,;:])", r"\1", cleaned)
    return cleaned.strip(" ,;")


_GARMENT_EQUIPMENT_RE = re.compile(
    r"\b(?:aprons?|blouses?|shirts?|trousers|pants|skirts?|dresses?|uniforms?|"
    r"boots?|shoes?|glasses|spectacles|hats?|caps?|coats?|jackets?|belts?|"
    r"badges?|ribbons?|lanyards?|socks?|stockings|scarves|scarf|cloaks?|capes?|"
    r"gloves?|armor|tunics?|gowns?)\b",
    re.IGNORECASE,
)

_PROP_HEAD_NOUN_RE = re.compile(
    r"\b(?:hangers?|racks?|stands?|hooks?|bags?|handbags?|purses?|box(?:es)?|cases?|"
    r"brush(?:es)?|horns?|pins?|clips?|boards?|baskets?|trolleys?|carts?|tags?|"
    r"mannequins?|shields?|swords?|staffs?|staves|wands?|ladles?|spoons?|trays?|"
    r"pans?|bedpans?|bats?|clubs?|hammers?|axes?|spears?|whips?|syringes?|"
    r"bottles?|jars?|tins?|cans?|mugs?|cups?|pots?|cauldrons?|dolls?|tedd(?:y|ies)|"
    r"plush(?:es|ies)?|books?|lamps?|chairs?)\b",
    re.IGNORECASE,
)


def _partition_equipment_items(
    equip: list[str],
    explicit_worn: list[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Split held weapons/props from worn garments cleanly, honoring explicit worn_costume."""
    held: list[str] = []
    worn: list[str] = []
    worn_seen: set[str] = set()
    for item in (explicit_worn or []):
        low = item.lower()
        if low and low not in worn_seen:
            worn_seen.add(low)
            worn.append(item)
    for item in equip:
        low = item.lower()
        if _PROP_HEAD_NOUN_RE.search(item):
            held.append(item)
        elif _GARMENT_EQUIPMENT_RE.search(item):
            if low not in worn_seen:
                worn_seen.add(low)
                worn.append(item)
        else:
            held.append(item)
    return held, worn


def build_identity_pose_prompts(
    identity: dict[str, Any] | None,
    poses: list[str],
    *,
    attack_archetype: str = "",
    hero_png_path: Path | None = None,
) -> tuple[dict[str, str], str]:
    """Generate strict anatomy/equipment-locked Character Kit prompts and negative prompt."""
    equip = _clean_str_list(identity.get("equipment") if identity else [])
    explicit_worn = _clean_str_list(identity.get("worn_costume") if identity else [])
    held_equip, worn_equip = _partition_equipment_items(equip, explicit_worn)
    non_human = is_non_humanoid_identity(identity)
    if identity:
        lock_text, neg_text = _identity_lock_clauses(identity, hero_png_path=hero_png_path)
    else:
        lock_text = "keeping the exact same head, eyes, horns or crest, armor markings, colors, weapons, and proportions as image1, strictly preserve exact colors, skin tone, and clothing hues of image1"
        neg_text = DEFAULT_MATTE_NEGATIVES

    arch_key = str(attack_archetype or "").strip().lower()
    if non_human and not held_equip:
        attack_motion = _BEAST_ATTACK_ARCHETYPE_PHRASES.get(
            arch_key,
            "Dynamic low beast pounce or natural strike lunge facing right",
        )
    else:
        attack_motion = _ATTACK_ARCHETYPE_PHRASES.get(arch_key, "Dynamic offensive combat strike lunge pose facing right")

    worn_clause = f"wearing {' and '.join(worn_equip)} cleanly intact" if worn_equip else ""
    held_action = (
        f"actively wielding and keeping {' and '.join(held_equip)} clearly visible in the hands"
        if held_equip
        else ("" if worn_clause else "forelimbs, jaws, horns, or talons extended forward in action")
    )
    equip_action = ", ".join(p for p in (held_action, worn_clause) if p)
    held_hurt = (
        f"still tightly gripping {' and '.join(held_equip)} despite stumbling"
        if held_equip
        else ("" if worn_clause else "keeping every horn, limb, wing, armor plate, and tail intact")
    )
    equip_hurt = ", ".join(p for p in (held_hurt, worn_clause) if p)
    held_ko = (
        f"keeping {' and '.join(held_equip)} intact on body or resting beside hands on the ground"
        if held_equip
        else ("" if worn_clause else "keeping all ears, tails, shell/scales/fur, horns, wings, and markings intact while collapsed horizontally")
    )
    equip_ko = ", ".join(p for p in (held_ko, worn_clause) if p)
    ko_lock_text = _strip_upright_pose_terms(lock_text)

    fighting_poses = {"idle_stance", "guard_block", "punch_strike", "kick_strike", "special_windup", "monster_roar", "ko_knockdown"}
    has_firearm = any(
        any(w in e.lower() for w in ("gun", "pistol", "rifle", "blaster", "firearm", "cannon"))
        for e in equip
    )
    if any(p in fighting_poses for p in poses) and not has_firearm:
        extra_neg = "gun, pistol, handgun, rifle, firearm, revolver, shotgun, extra weapon not in image1"
        neg_text = f"{neg_text}, {extra_neg}" if neg_text else extra_neg

    if non_human:
        templates = {
            "front": (
                f"Full-body front-facing creature battle pose looking straight toward camera, zero human body, {lock_text}, "
                "clear readable silhouette centered with generous margin on uniform solid #1B1E24 dark neutral matte background, zero ground plane, zero cast shadow, zero text"
            ),
            "back": (
                f"Full-body rear three-quarter creature view facing away from camera showing back, spine/shell/fur markings, and tail(s), zero human body, {lock_text}, "
                "full body centered with generous margin on uniform solid #1B1E24 dark neutral matte background, zero ground plane, zero cast shadow, zero text"
            ),
            "attack_pose": (
                f"{attack_motion}, single solo creature ONLY (exact same species and leg count as image1), {equip_action}, leaning weight aggressively forward with strong silhouette change vs image1, zero human body, zero humanoid mannequin, {lock_text}, "
                "full body centered with generous margin on uniform solid #1B1E24 dark neutral matte background, zero ground plane, zero cast shadow, zero text"
            ),
            "hurt_pose": (
                f"Side-view 2D game creature hit-stagger recoil reaction pose strictly facing right, single solo creature ONLY, recoiling backward off-balance in impact shock with natural paws/limbs planted and ears/head flinching, {equip_hurt}, {lock_text}, "
                "full body centered with generous margin on uniform solid #1B1E24 dark neutral matte background, zero ground plane, zero cast shadow, zero text"
            ),
            "idle_stance": (
                f"Side-view 2D game creature ready combat stance strictly facing right, single solo creature ONLY, balanced natural quadruped/beast posture coiled for action, {lock_text}, "
                "full body centered with generous margin on uniform solid #1B1E24 dark neutral matte background, zero ground plane, zero cast shadow, zero text"
            ),
            "guard_block": (
                f"Side-view 2D game creature defensive brace crouch stance strictly facing right, single solo creature ONLY, hunched low protecting head/body behind raised forelegs, shell, or wings, {equip_hurt}, {lock_text}, "
                "full body centered with generous margin on uniform solid #1B1E24 dark neutral matte background, zero ground plane, zero cast shadow, zero text"
            ),
            "punch_strike": (
                f"Side-view 2D game creature forward claw-swipe or paw strike strictly facing right, single solo creature ONLY, front paw/talon slashing horizontally toward right target while maintaining exact creature species from image1, {equip_action}, {lock_text}, "
                "full body centered with generous margin on uniform solid #1B1E24 dark neutral matte background, zero ground plane, zero cast shadow, zero text"
            ),
            "kick_strike": (
                f"Side-view 2D game creature leaping hind-kick or tail-whip strike strictly facing right, single solo creature ONLY, natural creature hind legs or tail whipping forcefully toward right edge, {equip_hurt}, {lock_text}, "
                "full body centered with generous margin on uniform solid #1B1E24 dark neutral matte background, zero ground plane, zero cast shadow, zero text"
            ),
            "special_windup": (
                f"Side-view 2D game creature special-move coil anticipation wind-up pose strictly facing right, single solo creature ONLY, crouched low with fur/crest/markings flaring in kinetic tension before attack, {equip_action}, {lock_text}, "
                "full body centered with generous margin on uniform solid #1B1E24 dark neutral matte background, zero ground plane, zero cast shadow, zero text"
            ),
            "monster_roar": (
                f"Side-view 2D game creature fierce elemental battle roar pose strictly facing right, single solo creature ONLY, chest puffed, head thrown up with jaws roaring and markings blazing, {equip_action}, {lock_text}, "
                "full body centered with generous margin on uniform solid #1B1E24 dark neutral matte background, zero ground plane, zero cast shadow, zero text"
            ),
            "ko_knockdown": (
                f"Side-view 2D game defeated fainted knockout pose strictly facing right, single solo creature ONLY, zero standing opponent, zero second figure, collapsed flat on its side or belly in exhausted fainted defeat (body width wider than body height, head resting low on ground level, eyes closed or dizzy, natural paws/limbs/tail lying limp, not standing upright), strictly preserving the exact creature species, head, ears, tail count, shell/scales/fur, and exact colors of image1, zero human body, zero humanoid mannequin, zero wooden dummy, zero clothing, {equip_ko}, {ko_lock_text}, "
                "full body centered with generous margin on uniform solid #1B1E24 dark neutral matte background, zero ground plane, zero cast shadow, zero text"
            ),
        }
    else:
        templates = {
            "front": (
                f"Full-body symmetrical front-facing idle battle pose looking straight toward camera, {lock_text}, "
                "clear readable silhouette centered with generous margin on uniform solid #1B1E24 dark neutral matte background, zero ground plane, zero cast shadow, zero text"
            ),
            "back": (
                f"Full-body rear three-quarter back view facing away from camera showing the back, shoulders, rear armor or cloak, and any carried gear over the shoulder, {lock_text}, "
                "full body centered with generous margin on uniform solid #1B1E24 dark neutral matte background, zero ground plane, zero cast shadow, zero text"
            ),
            "attack_pose": (
                f"{attack_motion}, single solo character ONLY, {equip_action}, leaning weight aggressively forward with strong silhouette change vs image1, {lock_text}, "
                "full body centered with generous margin on uniform solid #1B1E24 dark neutral matte background, zero ground plane, zero cast shadow, zero text"
            ),
            "hurt_pose": (
                f"Side-view 2D arcade fighting game hit-stagger recoil reaction pose strictly facing right, single solo character ONLY, knees bent, torso leaned sharply backward off-balance in impact shock, both forearms pulled defensively near torso and chin (NO raised cheering arms), {equip_hurt}, {lock_text}, "
                "full body centered with generous margin on uniform solid #1B1E24 dark neutral matte background, zero ground plane, zero cast shadow, zero text"
            ),
            "idle_stance": (
                f"Side-view 2D arcade fighting game ready combat stance strictly facing right, single solo character ONLY, knees bent in balanced footwork with fists raised or weapon held ready, {lock_text}, "
                "full body centered with generous margin on uniform solid #1B1E24 dark neutral matte background, zero ground plane, zero cast shadow, zero text"
            ),
            "guard_block": (
                f"Side-view 2D arcade fighting game tight defensive guard block stance strictly facing right, single solo character ONLY, forearms, gauntlets, shield, or held weapon from image1 raised in front of torso and chin protecting against an incoming strike, knees crouched low, {equip_hurt}, {lock_text}, "
                "full body centered with generous margin on uniform solid #1B1E24 dark neutral matte background, zero ground plane, zero cast shadow, zero text"
            ),
            "punch_strike": (
                f"Side-view 2D arcade fighting game committed forward punch or close-range melee strike strictly facing right, single solo character ONLY, rear foot planted, shoulders rotated forcefully forward toward right edge with unarmed bare fist or exact held melee prop from image1 extended horizontally toward right target, {equip_action}, {lock_text}, "
                "full body centered with generous margin on uniform solid #1B1E24 dark neutral matte background, zero ground plane, zero cast shadow, zero text"
            ),
            "kick_strike": (
                f"Side-view 2D arcade fighting game dynamic high or mid-level kick attack strictly facing right, single solo character ONLY, standing firmly on planted support leg while kicking opposite leg straight out toward right edge with torso counter-leaned, {equip_hurt}, {lock_text}, "
                "full body centered with generous margin on uniform solid #1B1E24 dark neutral matte background, zero ground plane, zero cast shadow, zero text"
            ),
            "special_windup": (
                f"Side-view 2D arcade fighting game dramatic special-move anticipation wind-up pose strictly facing right, single solo character ONLY, coiled low with arms/props drawn wide back building kinetic tension before release without bright flash washout, {equip_action}, {lock_text}, "
                "full body centered with generous margin on uniform solid #1B1E24 dark neutral matte background, zero ground plane, zero cast shadow, zero text"
            ),
            "monster_roar": (
                f"Side-view 2D arcade fighting game intimidating power-up roar and transformation-ready intimidation pose strictly facing right, single solo character ONLY, chest expanded, head thrown slightly up in fierce battle cry, hands/claws/weapon flared wide, {equip_action}, {lock_text}, "
                "full body centered with generous margin on uniform solid #1B1E24 dark neutral matte background, zero ground plane, zero cast shadow, zero text"
            ),
            "ko_knockdown": (
                f"Side-view 2D arcade fighting game defeated knockdown pose facing right, single solo character ONLY, zero standing opponent, zero second figure, lying flat horizontally on their back or side along the ground plane in total knockout collapse (body width wider than body height, head and feet stretched left-to-right at ground level, not standing upright), wide full-body horizontal silhouette from head to boots with generous blank #1B1E24 margin around all four edges, zoomed out so head and feet never touch frame borders, keeping all clothing, uniform, apron, and armor from image1 fully worn and intact covering chest and torso (no toplessness, NO bare chest, NO cleavage), {equip_ko}, {ko_lock_text}, "
                "full body centered with generous margin on uniform solid #1B1E24 dark neutral matte background, zero ground plane, zero cast shadow, zero text"
            ),
        }
    return {p: templates[p] for p in poses if p in templates}, neg_text


def build_identity_anim_prompt_suffix(identity: dict[str, Any] | None) -> tuple[str, str]:
    """Return short positive/negative lock clauses to inject into Wan 2.2 animation prompts."""
    if not identity:
        return "", ""
    anatomy = _clean_str_list(identity.get("anatomy_traits"))
    equip = _clean_str_list(identity.get("equipment"))
    explicit_worn = _clean_str_list(identity.get("worn_costume"))
    held_equip, worn_equip = _partition_equipment_items(equip, explicit_worn)
    neg_locks = _clean_str_list(identity.get("negative_locks"))

    pos_bits: list[str] = []
    if anatomy:
        pos_bits.append("keep " + ", ".join(anatomy[:3]))
    if held_equip:
        pos_bits.append("always keep " + ", ".join(held_equip[:2]) + " in hand")
    if worn_equip:
        pos_bits.append("keep wearing " + ", ".join(worn_equip[:3]) + " intact")
    pos_suffix = (", " + "; ".join(pos_bits)) if pos_bits else ""
    neg_suffix = (", " + ", ".join(neg_locks[:4])) if neg_locks else ""
    return pos_suffix, neg_suffix


def save_character_identity(
    characters_root: Path,
    payload: dict[str, Any],
    hero_png_path: Path,
) -> dict[str, Any]:
    """Persist `identity.json` atomically under `output/characters/<character_id>/`."""
    raw_id = str(payload.get("character_id") or payload.get("characterId") or payload.get("display_name") or "").strip()
    cid = sanitize_character_id(raw_id, hero_png_path.stem.split("_")[0] or "character")
    cdir = (characters_root / cid).resolve()
    cdir.relative_to(characters_root.resolve())
    cdir.mkdir(parents=True, exist_ok=True)
    ipath = cdir / "identity.json"

    prev: dict[str, Any] = {}
    if ipath.is_file():
        try:
            prev = json.loads(ipath.read_text(encoding="utf-8"))
        except Exception:
            prev = {}

    now_iso = datetime.now(timezone.utc).isoformat()
    sig = extract_hero_color_signature(hero_png_path)
    rec = {
        "character_id": cid,
        "display_name": str(payload.get("display_name") or payload.get("displayName") or prev.get("display_name") or cid).strip(),
        "hero_job_id": str(payload.get("hero_job_id") or payload.get("heroJobId") or "").strip(),
        "hero_file": str(payload.get("hero_file") or payload.get("heroFile") or hero_png_path.name).strip(),
        "species_archetype": str(payload.get("species_archetype") or payload.get("speciesArchetype") or "").strip(),
        "anatomy_traits": _clean_str_list(payload.get("anatomy_traits") if "anatomy_traits" in payload else payload.get("anatomyTraits")),
        "equipment": _clean_str_list(payload.get("equipment")),
        "worn_costume": _clean_str_list(payload.get("worn_costume") if "worn_costume" in payload else payload.get("wornCostume")),
        "color_palette": _clean_str_list(payload.get("color_palette") if "color_palette" in payload else payload.get("colorPalette")),
        "negative_locks": _clean_str_list(payload.get("negative_locks") if "negative_locks" in payload else payload.get("negativeLocks")),
        "hero_color_signature": sig,
        "created_by": str(payload.get("created_by") or payload.get("createdBy") or prev.get("created_by") or "user").strip()[:48],
        "created_at": prev.get("created_at") or now_iso,
        "updated_at": now_iso,
    }
    from studio_runtime import resource_locks  # noqa: PLC0415

    resource_locks.atomic_write_json(ipath, rec)
    return rec


def load_character_identity(characters_root: Path, character_id: str) -> dict[str, Any]:
    cid = str(character_id or "").strip()
    if not cid or not SAFE_ID_RE.match(cid) or cid in (".", ".."):
        raise ValueError(f"Invalid character_id: {character_id}")
    ipath = (characters_root / cid / "identity.json").resolve()
    ipath.relative_to(characters_root.resolve())
    if not ipath.is_file():
        raise FileNotFoundError(f"Character identity not found: {cid}")
    return json.loads(ipath.read_text(encoding="utf-8"))


def update_character_identity(
    characters_root: Path,
    character_id: str,
    patch: dict[str, Any],
) -> dict[str, Any]:
    """Update editable fields on an existing saved character identity atomically."""
    rec = load_character_identity(characters_root, character_id)
    cid = str(rec["character_id"])
    ipath = (characters_root / cid / "identity.json").resolve()
    if "display_name" in patch or "displayName" in patch:
        val = str(patch.get("display_name") if "display_name" in patch else patch.get("displayName") or "").strip()
        if val:
            rec["display_name"] = val
    if "species_archetype" in patch or "speciesArchetype" in patch:
        rec["species_archetype"] = str(
            patch.get("species_archetype") if "species_archetype" in patch else patch.get("speciesArchetype") or ""
        ).strip()
    for snake, camel in (
        ("anatomy_traits", "anatomyTraits"),
        ("equipment", "equipment"),
        ("worn_costume", "wornCostume"),
        ("color_palette", "colorPalette"),
        ("negative_locks", "negativeLocks"),
    ):
        if snake in patch or camel in patch:
            raw_list = patch.get(snake) if snake in patch else patch.get(camel)
            rec[snake] = _clean_str_list(raw_list)
    rec["updated_at"] = datetime.now(timezone.utc).isoformat()
    from studio_runtime import resource_locks  # noqa: PLC0415

    resource_locks.atomic_write_json(ipath, rec)
    return rec


def delete_character_identity(characters_root: Path, character_id: str) -> bool:
    """Delete a saved character identity directory safely."""
    cid = str(character_id or "").strip()
    if not cid or not SAFE_ID_RE.match(cid) or cid in (".", ".."):
        raise ValueError(f"Invalid character_id: {character_id}")
    root_res = characters_root.resolve()
    cdir = (root_res / cid).resolve()
    cdir.relative_to(root_res)
    if cdir == root_res or not cdir.is_dir():
        raise FileNotFoundError(f"Character identity not found: {cid}")
    shutil.rmtree(cdir)
    return True


def list_character_identities(characters_root: Path) -> list[dict[str, Any]]:
    if not characters_root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for d in sorted(characters_root.iterdir()):
        if not d.is_dir():
            continue
        ipath = d / "identity.json"
        if ipath.is_file():
            try:
                out.append(json.loads(ipath.read_text(encoding="utf-8")))
            except Exception:
                continue
    out.sort(key=lambda r: str(r.get("updated_at") or ""), reverse=True)
    return out
