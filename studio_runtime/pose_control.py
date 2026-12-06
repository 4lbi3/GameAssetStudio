"""Spatial OpenPose/DWpose skeleton maps, neutral depth mannequins, and animated pose sequences for ControlNet & Wan-Control/VACE."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter

# Negative prompt guardrail for soft-reference fallback (prevents Qwen-Edit painting guide lines as props/weapons)
ANTI_STICK_GUIDE_NEGATIVE = (
    "stick figure, colored guide lines, orange stick, neon skeleton, wireframe overlay, "
    "diagram grid lines, floating golden hook, mannequin drawing lines, "
    "gray mannequin, featureless blank dummy, smooth sphere head, blank robot mannequin"
)

# Canonical OpenPose / DWpose COCO-18 bone connections (0-indexed) and standard RGB limb palette
# Keypoints: 0:nose, 1:neck, 2:r_shoulder, 3:r_elbow, 4:r_wrist, 5:l_shoulder, 6:l_elbow, 7:l_wrist,
#            8:r_hip, 9:r_knee, 10:r_ankle, 11:l_hip, 12:l_knee, 13:l_ankle,
#            14:r_eye, 15:l_eye, 16:r_ear, 17:l_ear
OPENPOSE_LIMBS: tuple[tuple[int, int, tuple[int, int, int]], ...] = (
    (1, 2, (255, 0, 0)),
    (1, 5, (255, 85, 0)),
    (2, 3, (255, 170, 0)),
    (3, 4, (255, 255, 0)),
    (5, 6, (170, 255, 0)),
    (6, 7, (85, 255, 0)),
    (1, 8, (0, 255, 0)),
    (8, 9, (0, 255, 85)),
    (9, 10, (0, 255, 170)),
    (1, 11, (0, 255, 255)),
    (11, 12, (0, 170, 255)),
    (12, 13, (0, 85, 255)),
    (1, 0, (0, 0, 255)),
    (0, 14, (85, 0, 255)),
    (14, 16, (170, 0, 255)),
    (0, 15, (255, 0, 255)),
    (15, 17, (255, 0, 170)),
)

OPENPOSE_KEYPOINT_COLORS: tuple[tuple[int, int, int], ...] = (
    (255, 0, 0),
    (255, 85, 0),
    (255, 170, 0),
    (255, 255, 0),
    (170, 255, 0),
    (85, 255, 0),
    (0, 255, 0),
    (0, 255, 85),
    (0, 255, 170),
    (0, 255, 255),
    (0, 170, 255),
    (0, 85, 255),
    (0, 0, 255),
    (85, 0, 255),
    (170, 0, 255),
    (255, 0, 255),
    (255, 0, 170),
    (255, 0, 85),
)

# Normalized [0..1] 512-space templates: dict of named joints -> (x, y) on 512x512 canvas
_POSE_TEMPLATES_512: dict[str, dict[str, tuple[float, float]]] = {
    "idle_stance": {
        "head": (256, 118), "neck": (256, 162),
        "r_sh": (278, 176), "r_el": (298, 226), "r_wr": (322, 206),
        "l_sh": (232, 178), "l_el": (214, 228), "l_wr": (244, 214),
        "r_hip": (272, 286), "r_kn": (294, 372), "r_an": (316, 456),
        "l_hip": (238, 286), "l_kn": (214, 374), "l_an": (192, 456),
    },
    "front": {
        "head": (256, 114), "neck": (256, 158),
        "r_sh": (208, 174), "r_el": (188, 238), "r_wr": (182, 294),
        "l_sh": (304, 174), "l_el": (324, 238), "l_wr": (330, 294),
        "r_hip": (228, 286), "r_kn": (224, 372), "r_an": (220, 456),
        "l_hip": (284, 286), "l_kn": (288, 372), "l_an": (292, 456),
    },
    "back": {
        "head": (256, 114), "neck": (256, 158),
        "r_sh": (304, 174), "r_el": (324, 238), "r_wr": (330, 294),
        "l_sh": (208, 174), "l_el": (188, 238), "l_wr": (182, 294),
        "r_hip": (284, 286), "r_kn": (288, 372), "r_an": (292, 456),
        "l_hip": (228, 286), "l_kn": (224, 372), "l_an": (220, 456),
    },
    "guard_block": {
        "head": (242, 140), "neck": (246, 182),
        "r_sh": (268, 194), "r_el": (310, 218), "r_wr": (314, 154),
        "l_sh": (226, 196), "l_el": (286, 224), "l_wr": (290, 160),
        "r_hip": (252, 304), "r_kn": (292, 378), "r_an": (328, 456),
        "l_hip": (218, 304), "l_kn": (192, 382), "l_an": (168, 456),
    },
    "punch_strike": {
        "head": (284, 116), "neck": (274, 158),
        "r_sh": (292, 168), "r_el": (364, 162), "r_wr": (452, 160),
        "l_sh": (246, 174), "l_el": (206, 204), "l_wr": (168, 184),
        "r_hip": (254, 274), "r_kn": (306, 362), "r_an": (358, 456),
        "l_hip": (218, 274), "l_kn": (182, 366), "l_an": (142, 456),
    },
    "attack_pose": {
        "head": (286, 118), "neck": (274, 160),
        "r_sh": (294, 168), "r_el": (366, 152), "r_wr": (448, 134),
        "l_sh": (244, 174), "l_el": (200, 208), "l_wr": (166, 190),
        "r_hip": (256, 276), "r_kn": (314, 362), "r_an": (368, 456),
        "l_hip": (216, 276), "l_kn": (176, 366), "l_an": (136, 456),
    },
    "kick_strike": {
        "head": (200, 118), "neck": (212, 160),
        "r_sh": (234, 172), "r_el": (264, 196), "r_wr": (300, 178),
        "l_sh": (190, 174), "l_el": (184, 204), "l_wr": (222, 190),
        "r_hip": (246, 268), "r_kn": (338, 248), "r_an": (446, 232),
        "l_hip": (220, 268), "l_kn": (224, 362), "l_an": (212, 456),
    },
    "special_windup": {
        "head": (228, 126), "neck": (236, 168),
        "r_sh": (258, 176), "r_el": (212, 140), "r_wr": (174, 100),
        "l_sh": (214, 178), "l_el": (264, 196), "l_wr": (316, 174),
        "r_hip": (254, 288), "r_kn": (302, 372), "r_an": (346, 456),
        "l_hip": (218, 288), "l_kn": (184, 376), "l_an": (152, 456),
    },
    "monster_roar": {
        "head": (256, 108), "neck": (256, 154),
        "r_sh": (304, 168), "r_el": (364, 146), "r_wr": (412, 114),
        "l_sh": (208, 168), "l_el": (148, 146), "l_wr": (100, 114),
        "r_hip": (282, 286), "r_kn": (318, 372), "r_an": (348, 456),
        "l_hip": (230, 286), "l_kn": (194, 372), "l_an": (164, 456),
    },
    "hurt_pose": {
        "head": (194, 126), "neck": (206, 174),
        "r_sh": (228, 184), "r_el": (252, 206), "r_wr": (294, 174),
        "l_sh": (192, 186), "l_el": (232, 218), "l_wr": (266, 196),
        "r_hip": (256, 286), "r_kn": (296, 372), "r_an": (332, 456),
        "l_hip": (228, 286), "l_kn": (194, 376), "l_an": (176, 456),
    },
    "ko_knockdown": {
        "head": (96, 256), "neck": (148, 268),
        "r_sh": (156, 288), "r_el": (194, 318), "r_wr": (244, 324),
        "l_sh": (144, 250), "l_el": (132, 232), "l_wr": (88, 224),
        "r_hip": (276, 294), "r_kn": (360, 298), "r_an": (436, 314),
        "l_hip": (268, 270), "l_kn": (350, 260), "l_an": (424, 286),
    },
}

# Compass direction turnaround aliases (4-dir and 8-dir)
_COMPASS_TEMPLATES_512: dict[str, dict[str, tuple[float, float]]] = {
    "s": _POSE_TEMPLATES_512["front"],
    "n": _POSE_TEMPLATES_512["back"],
    "e": {
        "head": (264, 114), "neck": (256, 158),
        "r_sh": (264, 174), "r_el": (280, 238), "r_wr": (294, 294),
        "l_sh": (246, 174), "l_el": (236, 238), "l_wr": (248, 292),
        "r_hip": (262, 286), "r_kn": (274, 372), "r_an": (284, 456),
        "l_hip": (244, 286), "l_kn": (236, 372), "l_an": (228, 456),
    },
    "se": {
        "head": (262, 114), "neck": (256, 158),
        "r_sh": (224, 174), "r_el": (212, 238), "r_wr": (218, 294),
        "l_sh": (290, 174), "l_el": (306, 238), "l_wr": (314, 294),
        "r_hip": (238, 286), "r_kn": (236, 372), "r_an": (234, 456),
        "l_hip": (276, 286), "l_kn": (284, 372), "l_an": (292, 456),
    },
    "ne": {
        "head": (260, 114), "neck": (256, 158),
        "r_sh": (290, 174), "r_el": (306, 238), "r_wr": (314, 294),
        "l_sh": (224, 174), "l_el": (212, 238), "l_wr": (216, 292),
        "r_hip": (276, 286), "r_kn": (282, 372), "r_an": (288, 456),
        "l_hip": (238, 286), "l_kn": (234, 372), "l_an": (230, 456),
    },
}


def _mirror_template_x(tpl: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    for k, (x, y) in tpl.items():
        if k.startswith("l_"):
            new_k = "r_" + k[2:]
        elif k.startswith("r_"):
            new_k = "l_" + k[2:]
        else:
            new_k = k
        out[new_k] = (512.0 - x, y)
    return out


_COMPASS_TEMPLATES_512["w"] = _mirror_template_x(_COMPASS_TEMPLATES_512["e"])
_COMPASS_TEMPLATES_512["sw"] = _mirror_template_x(_COMPASS_TEMPLATES_512["se"])
_COMPASS_TEMPLATES_512["nw"] = _mirror_template_x(_COMPASS_TEMPLATES_512["ne"])

SUPPORTED_POSE_TEMPLATES = frozenset(set(_POSE_TEMPLATES_512) | set(_COMPASS_TEMPLATES_512))


def get_pose_template(pose_or_dir: str) -> dict[str, tuple[float, float]] | None:
    """Return canonical 512-space joint dict for any fighting pose or compass direction."""
    key = str(pose_or_dir or "").strip().lower()
    if key in _POSE_TEMPLATES_512:
        return dict(_POSE_TEMPLATES_512[key])
    if key in _COMPASS_TEMPLATES_512:
        return dict(_COMPASS_TEMPLATES_512[key])
    return None


def _template_to_coco18(
    tpl: dict[str, tuple[float, float]],
    *,
    show_face: bool = True,
) -> list[tuple[float, float] | None]:
    """Convert named joint dict into COCO-18 keypoints list."""
    head = tpl["head"]
    neck = tpl["neck"]
    dx = head[0] - neck[0]
    dy = head[1] - neck[1]
    hlen = max(12.0, math.hypot(dx, dy))
    ux, uy = dx / hlen, dy / hlen
    px, py = -uy, ux  # perpendicular
    nose = head
    r_eye = (head[0] - px * 8.0 + ux * 4.0, head[1] - py * 8.0 + uy * 4.0) if show_face else None
    l_eye = (head[0] + px * 8.0 + ux * 4.0, head[1] + py * 8.0 + uy * 4.0) if show_face else None
    r_ear = (head[0] - px * 16.0 - ux * 2.0, head[1] - py * 16.0 - uy * 2.0) if show_face else None
    l_ear = (head[0] + px * 16.0 - ux * 2.0, head[1] + py * 16.0 - uy * 2.0) if show_face else None
    return [
        nose,
        neck,
        tpl["r_sh"], tpl["r_el"], tpl["r_wr"],
        tpl["l_sh"], tpl["l_el"], tpl["l_wr"],
        tpl["r_hip"], tpl["r_kn"], tpl["r_an"],
        tpl["l_hip"], tpl["l_kn"], tpl["l_an"],
        r_eye, l_eye, r_ear, l_ear,
    ]


def render_openpose_image(
    pose_or_dir: str,
    *,
    width: int = 512,
    height: int = 512,
    joints_512: dict[str, tuple[float, float]] | None = None,
) -> Image.Image:
    """Render a standard black-background COCO-18 OpenPose/DWpose skeleton map for ControlNet/Wan-Control."""
    role = str(pose_or_dir or "idle_stance").strip().lower()
    tpl = joints_512 or get_pose_template(role) or _POSE_TEMPLATES_512["idle_stance"]
    show_face = role not in {"back", "n", "ne", "nw"}
    kps = _template_to_coco18(tpl, show_face=show_face)

    w, h = max(64, int(width)), max(64, int(height))
    sx = w / 512.0
    sy = h / 512.0
    scale = min(sx, sy)
    ox = (w - 512.0 * scale) * 0.5
    oy = (h - 512.0 * scale) * 0.5

    def to_px(pt: tuple[float, float]) -> tuple[int, int]:
        return (int(round(ox + pt[0] * scale)), int(round(oy + pt[1] * scale)))

    im = Image.new("RGB", (w, h), (0, 0, 0))
    draw = ImageDraw.Draw(im)
    lw = max(4, int(round(10.0 * scale)))
    jr = max(4, int(round(9.0 * scale)))

    for a_idx, b_idx, col in OPENPOSE_LIMBS:
        pa, pb = kps[a_idx], kps[b_idx]
        if pa is None or pb is None:
            continue
        draw.line([to_px(pa), to_px(pb)], fill=col, width=lw)

    for idx, pt in enumerate(kps):
        if pt is None:
            continue
        cx, cy = to_px(pt)
        col = OPENPOSE_KEYPOINT_COLORS[idx % len(OPENPOSE_KEYPOINT_COLORS)]
        draw.ellipse([cx - jr, cy - jr, cx + jr, cy + jr], fill=col)

    return im


def render_openpose_skeleton(
    pose_or_dir: str,
    out_path: Path,
    *,
    size: int = 512,
    width: int | None = None,
    height: int | None = None,
    joints_512: dict[str, tuple[float, float]] | None = None,
) -> Path:
    """Write a COCO-18 OpenPose skeleton PNG to disk."""
    w = int(width or size)
    h = int(height or size)
    im = render_openpose_image(pose_or_dir, width=w, height=h, joints_512=joints_512)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, "PNG")
    return out_path


def render_monochrome_depth_mannequin(
    pose_or_dir: str,
    out_path: Path,
    *,
    size: int = 512,
    width: int | None = None,
    height: int | None = None,
    bg_rgb: tuple[int, int, int] = (27, 30, 36),
    joints_512: dict[str, tuple[float, float]] | None = None,
) -> Path:
    """Render a neutral grayscale volumetric depth mannequin with zero colored sticks or grid lines."""
    role = str(pose_or_dir or "idle_stance").strip().lower()
    tpl = joints_512 or get_pose_template(role) or _POSE_TEMPLATES_512["idle_stance"]
    w = max(128, int(width or size))
    h = max(128, int(height or size))
    k = min(w / 512.0, h / 512.0)
    ox = (w - 512.0 * k) * 0.5
    oy = (h - 512.0 * k) * 0.5

    def pt(key: str) -> tuple[int, int]:
        x, y = tpl[key]
        return (int(round(ox + x * k)), int(round(oy + y * k)))

    # Neutral matte (#1B1E24 for soft edit refs) or pure black (0,0,0 for depth ControlNet / Wan Fun-Control).
    # For soft Qwen-Image-Edit references, keep low-contrast soft ghost shading (56..108) + wider blur so
    # Qwen reads pure posture geometry without mistaking the silhouette for a metallic gray robot character.
    bg_tuple = tuple(int(c) for c in bg_rgb[:3])
    is_soft_ref = bg_tuple != (0, 0, 0)
    im = Image.new("RGB", (w, h), bg_tuple)
    draw = ImageDraw.Draw(im)

    limb_w = max(10, int(round(26 * k)))
    fore_w = max(9, int(round(22 * k)))
    leg_w = max(12, int(round(30 * k)))
    head_r = max(16, int(round(34 * k)))

    def _sh(depth_val: int) -> int:
        if not is_soft_ref:
            return depth_val
        # Compress 108..232 -> soft low-contrast 56..106 over #1B1E24
        return int(round(56 + (max(0, depth_val - 108) / 124.0) * 50.0))

    def capsule(a: tuple[int, int], b: tuple[int, int], width_px: int, shade: int) -> None:
        s_val = _sh(shade)
        col = (s_val, s_val, s_val)
        draw.line([a, b], fill=col, width=width_px)
        r = max(2, width_px // 2)
        draw.ellipse([a[0] - r, a[1] - r, a[0] + r, a[1] + r], fill=col)
        draw.ellipse([b[0] - r, b[1] - r, b[0] + r, b[1] + r], fill=col)

    # Back limbs darker grayscale, front limbs brighter grayscale (clean depth ordering, zero chroma)
    capsule(pt("l_hip"), pt("l_kn"), leg_w, 108)
    capsule(pt("l_kn"), pt("l_an"), max(8, int(round(leg_w * 0.85))), 108)
    capsule(pt("l_sh"), pt("l_el"), limb_w, 118)
    capsule(pt("l_el"), pt("l_wr"), fore_w, 126)

    # Broad armored/heroic torso polygon (shoulders -> hips)
    torso_poly = [pt("l_sh"), pt("r_sh"), pt("r_hip"), pt("l_hip")]
    t_sh = _sh(156)
    draw.polygon(torso_poly, fill=(t_sh, t_sh, t_sh))
    capsule(pt("l_sh"), pt("r_sh"), max(12, int(round(28 * k))), 162)
    capsule(pt("l_hip"), pt("r_hip"), max(10, int(round(24 * k))), 150)

    # Front limbs
    capsule(pt("r_hip"), pt("r_kn"), leg_w, 186)
    capsule(pt("r_kn"), pt("r_an"), max(8, int(round(leg_w * 0.85))), 192)
    capsule(pt("r_sh"), pt("r_el"), limb_w, 206)
    capsule(pt("r_el"), pt("r_wr"), fore_w, 224)

    # Neck & head
    capsule(pt("neck"), pt("head"), max(8, int(round(16 * k))), 178)
    hx, hy = pt("head")
    h_sh = _sh(232)
    draw.ellipse([hx - head_r, hy - head_r, hx + head_r, hy + head_r], fill=(h_sh, h_sh, h_sh))

    blur_r = max(1.8, 3.4 * k) if is_soft_ref else max(0.8, 1.5 * k)
    im = im.filter(ImageFilter.GaussianBlur(radius=blur_r))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, "PNG")
    return out_path


def _lerp_joints(
    a: dict[str, tuple[float, float]],
    b: dict[str, tuple[float, float]],
    t: float,
) -> dict[str, tuple[float, float]]:
    w = max(0.0, min(1.0, float(t)))
    return {
        k: (a[k][0] * (1.0 - w) + b[k][0] * w, a[k][1] * (1.0 - w) + b[k][1] * w)
        for k in a
    }


def _offset_joints(
    tpl: dict[str, tuple[float, float]],
    offsets: dict[str, tuple[float, float]],
) -> dict[str, tuple[float, float]]:
    out = dict(tpl)
    for k, (dx, dy) in offsets.items():
        if k in out:
            out[k] = (out[k][0] + dx, out[k][1] + dy)
    return out


_JOINT_ALIASES: dict[str, str] = {
    "nose": "head",
    "head": "head",
    "neck": "neck",
    "l_shoulder": "l_sh",
    "left_shoulder": "l_sh",
    "shoulder_l": "l_sh",
    "l_sh": "l_sh",
    "l_elbow": "l_el",
    "left_elbow": "l_el",
    "elbow_l": "l_el",
    "l_el": "l_el",
    "l_hand": "l_wr",
    "left_hand": "l_wr",
    "hand_l": "l_wr",
    "l_wrist": "l_wr",
    "left_wrist": "l_wr",
    "wrist_l": "l_wr",
    "l_wr": "l_wr",
    "r_shoulder": "r_sh",
    "right_shoulder": "r_sh",
    "shoulder_r": "r_sh",
    "r_sh": "r_sh",
    "r_elbow": "r_el",
    "right_elbow": "r_el",
    "elbow_r": "r_el",
    "r_el": "r_el",
    "r_hand": "r_wr",
    "right_hand": "r_wr",
    "hand_r": "r_wr",
    "r_wrist": "r_wr",
    "right_wrist": "r_wr",
    "wrist_r": "r_wr",
    "r_wr": "r_wr",
    "l_hip": "l_hip",
    "left_hip": "l_hip",
    "hip_l": "l_hip",
    "r_hip": "r_hip",
    "right_hip": "r_hip",
    "hip_r": "r_hip",
    "l_knee": "l_kn",
    "left_knee": "l_kn",
    "knee_l": "l_kn",
    "l_kn": "l_kn",
    "l_foot": "l_an",
    "left_foot": "l_an",
    "foot_l": "l_an",
    "l_ankle": "l_an",
    "left_ankle": "l_an",
    "ankle_l": "l_an",
    "l_an": "l_an",
    "r_knee": "r_kn",
    "right_knee": "r_kn",
    "knee_r": "r_kn",
    "r_kn": "r_kn",
    "r_foot": "r_an",
    "right_foot": "r_an",
    "foot_r": "r_an",
    "r_ankle": "r_an",
    "right_ankle": "r_an",
    "ankle_r": "r_an",
    "r_an": "r_an",
}


def normalize_custom_pose_joints(raw_joints: dict[str, Any]) -> dict[str, tuple[float, float]]:
    """Normalize [0..1] UI mannequin or 512-space COCO-18 joint coords into clamped 512-space pose dict."""
    if not isinstance(raw_joints, dict) or not raw_joints:
        raise ValueError("raw_joints must be a non-empty object")
    parsed: dict[str, tuple[float, float]] = {}
    max_val = 0.0
    pelvis_raw: tuple[float, float] | None = None
    for raw_k, raw_pt in raw_joints.items():
        k = str(raw_k or "").strip().lower()
        if not isinstance(raw_pt, (list, tuple)) or len(raw_pt) < 2:
            continue
        try:
            fx = float(raw_pt[0])
            fy = float(raw_pt[1])
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(fx) and math.isfinite(fy)):
            continue
        max_val = max(max_val, abs(fx), abs(fy))
        if k == "pelvis":
            pelvis_raw = (fx, fy)
        else:
            canon = _JOINT_ALIASES.get(k)
            if canon:
                parsed[canon] = (fx, fy)

    if not parsed and pelvis_raw is None:
        raise ValueError("No recognized valid pose joint coordinates found in raw_joints")

    scale = 512.0 if max_val <= 1.5 else 1.0
    out: dict[str, tuple[float, float]] = dict(_POSE_TEMPLATES_512["idle_stance"])
    for canon, (fx, fy) in parsed.items():
        out[canon] = (fx * scale, fy * scale)
    if pelvis_raw is not None:
        px, py = pelvis_raw[0] * scale, pelvis_raw[1] * scale
        sh_left_greater = out["l_sh"][0] > out["r_sh"][0]
        if "l_hip" not in parsed:
            out["l_hip"] = (px + 16.0, py) if sh_left_greater else (px - 16.0, py)
        if "r_hip" not in parsed:
            out["r_hip"] = (px - 16.0, py) if sh_left_greater else (px + 16.0, py)
    return {
        k: (round(max(8.0, min(504.0, v[0])), 2), round(max(8.0, min(504.0, v[1])), 2))
        for k, v in out.items()
    }


def describe_pose_kinematics(joints_512: dict[str, tuple[float, float]]) -> str:
    """Summarize posture and limb positions from normalized 512-space COCO-18 joints for prompt guidance."""
    if not joints_512:
        return ""
    head_x, head_y = joints_512.get("head", (256.0, 120.0))
    hip_x = 0.5 * (joints_512.get("l_hip", (240.0, 286.0))[0] + joints_512.get("r_hip", (272.0, 286.0))[0])
    hip_y = 0.5 * (joints_512.get("l_hip", (240.0, 286.0))[1] + joints_512.get("r_hip", (272.0, 286.0))[1])
    sh_y = 0.5 * (joints_512.get("l_sh", (232.0, 178.0))[1] + joints_512.get("r_sh", (278.0, 176.0))[1])
    cues: list[str] = []
    if abs(head_y - hip_y) < 60.0 and abs(head_x - hip_x) > 100.0:
        cues.append("horizontal knocked-down body posture on floor")
    elif hip_y > 340.0:
        cues.append("low crouching stance")
    elif head_y < 100.0:
        cues.append("airborne high-leap posture")
    else:
        cues.append("athletic fighting stance")

    l_wr = joints_512.get("l_wr", (244.0, 214.0))
    r_wr = joints_512.get("r_wr", (322.0, 206.0))
    if r_wr[1] < head_y - 10.0:
        cues.append("right fist thrust high overhead (uppercut)")
    elif abs(r_wr[0] - hip_x) > 130.0:
        cues.append("right arm fully extended in forward punch/strike")
    if l_wr[1] < sh_y - 20.0:
        cues.append("left guard hand raised high")

    r_an = joints_512.get("r_an", (316.0, 456.0))
    l_an = joints_512.get("l_an", (192.0, 456.0))
    if r_an[1] < hip_y + 40.0 and abs(r_an[0] - hip_x) > 110.0:
        cues.append("right leg extended outward in high kick")
    elif l_an[1] < hip_y + 40.0 and abs(l_an[0] - hip_x) > 110.0:
        cues.append("left leg extended outward in high kick")
    elif abs(r_an[0] - l_an[0]) > 160.0:
        cues.append("wide planted footwork lunge")
    return ", ".join(cues)


def render_custom_pose_sequence(
    pose_keyframes: list[dict[str, Any]],
    out_dir: Path,
    *,
    frame_count: int = 17,
    width: int = 512,
    height: int = 512,
    facing: str = "e",
    style: str = "openpose",
    return_to_start: bool = True,
) -> list[Path]:
    """Interpolate 1..6 custom COCO-18 keyframes into a smooth skeleton or depth pose control sequence."""
    if not isinstance(pose_keyframes, list) or not pose_keyframes:
        raise ValueError("pose_keyframes must be a non-empty list")
    parsed_kf: list[tuple[float, dict[str, tuple[float, float]]]] = []
    entries = pose_keyframes[:6]
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            continue
        raw_j = entry.get("joints") if isinstance(entry.get("joints"), dict) else entry
        norm_j = normalize_custom_pose_joints(raw_j)
        t_raw = entry.get("t") if "t" in entry else None
        t_val = float(t_raw) if t_raw is not None else (idx / float(max(1, len(entries) - 1)))
        parsed_kf.append((max(0.0, min(1.0, t_val)), norm_j))
    if not parsed_kf:
        raise ValueError("No valid custom pose keyframes supplied")

    fac = str(facing or "e").strip().lower()
    mirror_x = fac in {"w", "sw", "nw", "left"}
    base_idle = dict(_POSE_TEMPLATES_512["idle_stance"])
    if fac in {"s", "front"}:
        base_idle = dict(_POSE_TEMPLATES_512["front"])
    elif fac in {"n", "back"}:
        base_idle = dict(_POSE_TEMPLATES_512["back"])

    if len(parsed_kf) == 1:
        if return_to_start:
            timeline: list[tuple[float, dict[str, tuple[float, float]]]] = [
                (0.0, base_idle),
                (0.5, parsed_kf[0][1]),
                (1.0, base_idle),
            ]
        else:
            timeline = [
                (0.0, base_idle),
                (1.0, parsed_kf[0][1]),
            ]
    else:
        timeline = sorted(parsed_kf, key=lambda x: x[0])

    n = max(5, int(frame_count))
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    role_hint = "back" if fac in {"n", "back"} else "custom_pose"
    use_depth = str(style or "openpose").strip().lower() in ("depth", "depth_mannequin", "mannequin")

    for i in range(n):
        phase = float(i) / float(max(1, n - 1))
        if phase <= timeline[0][0]:
            joints = dict(timeline[0][1])
        elif phase >= timeline[-1][0]:
            joints = dict(timeline[-1][1])
        else:
            joints = dict(timeline[-1][1])
            for seg_i in range(len(timeline) - 1):
                t0, j0 = timeline[seg_i]
                t1, j1 = timeline[seg_i + 1]
                if t0 <= phase <= t1:
                    span = max(1e-6, t1 - t0)
                    joints = _lerp_joints(j0, j1, (phase - t0) / span)
                    break

        if mirror_x:
            joints = _mirror_template_x(joints)

        frame_p = out_dir / f"pose_{i:04d}.png"
        if use_depth:
            render_monochrome_depth_mannequin(
                role_hint, frame_p, width=width, height=height, bg_rgb=(0, 0, 0), joints_512=joints
            )
        else:
            render_openpose_skeleton(
                role_hint, frame_p, width=width, height=height, joints_512=joints
            )
        paths.append(frame_p)
    return paths


def render_action_pose_sequence(
    action: str,
    out_dir: Path,
    *,
    frame_count: int = 17,
    width: int = 512,
    height: int = 512,
    facing: str = "e",
    style: str = "openpose",
    custom_pose_keyframes: list[dict[str, Any]] | None = None,
    return_to_start: bool = True,
) -> list[Path]:
    """Generate a smooth multi-frame pose/depth control video sequence for Wan 2.2 Fun Control / VACE."""
    if custom_pose_keyframes:
        return render_custom_pose_sequence(
            custom_pose_keyframes,
            out_dir,
            frame_count=frame_count,
            width=width,
            height=height,
            facing=facing,
            style=style,
            return_to_start=return_to_start,
        )
    act = str(action or "walk").strip().lower()
    fac = str(facing or "e").strip().lower()
    n = max(5, int(frame_count))
    out_dir.mkdir(parents=True, exist_ok=True)

    mirror_x = fac in {"w", "sw", "nw", "left"}
    base_idle = _POSE_TEMPLATES_512["idle_stance"]
    if fac in {"s", "front"}:
        base_idle = _POSE_TEMPLATES_512["front"]
    elif fac in {"n", "back"}:
        base_idle = _POSE_TEMPLATES_512["back"]

    # High-amplitude 4-stage attack keyframes (anticipation -> explosive lunge -> downward follow-through -> stance)
    attack_windup = _offset_joints(base_idle, {
        "head": (-36.0, 26.0), "neck": (-34.0, 26.0),
        "r_sh": (-44.0, 24.0), "l_sh": (-20.0, 28.0),
        "r_el": (-86.0, -18.0), "r_wr": (-108.0, -56.0),
        "l_el": (16.0, 12.0), "l_wr": (36.0, -10.0),
        "r_hip": (-28.0, 26.0), "l_hip": (-18.0, 26.0),
        "r_kn": (-16.0, 18.0), "l_kn": (16.0, 22.0),
        "r_an": (-18.0, 0.0), "l_an": (14.0, 0.0),
    })
    attack_lunge = _offset_joints(base_idle, {
        "head": (58.0, 22.0), "neck": (52.0, 24.0),
        "r_sh": (64.0, 20.0), "l_sh": (36.0, 28.0),
        "r_el": (122.0, 6.0), "r_wr": (176.0, -4.0),
        "l_el": (-26.0, 26.0), "l_wr": (-66.0, 32.0),
        "r_hip": (36.0, 24.0), "l_hip": (24.0, 24.0),
        "r_kn": (68.0, 18.0), "l_kn": (-18.0, 12.0),
        "r_an": (72.0, 0.0), "l_an": (-34.0, 0.0),
    })
    attack_follow = _offset_joints(base_idle, {
        "head": (48.0, 36.0), "neck": (44.0, 36.0),
        "r_sh": (52.0, 38.0), "l_sh": (26.0, 34.0),
        "r_el": (98.0, 56.0), "r_wr": (136.0, 96.0),
        "l_el": (-22.0, 18.0), "l_wr": (-54.0, 4.0),
        "r_hip": (28.0, 28.0), "l_hip": (18.0, 28.0),
        "r_kn": (58.0, 22.0), "l_kn": (-14.0, 14.0),
        "r_an": (60.0, 0.0), "l_an": (-28.0, 0.0),
    })

    paths: list[Path] = []
    for i in range(n):
        phase = float(i) / float(max(1, n - 1))
        rad = phase * 2.0 * math.pi

        if any(k in act for k in ("walk", "run")):
            amp = 1.35 if "run" in act else 1.0
            stride = math.sin(rad) * 58.0 * amp
            lift_r = max(0.0, math.cos(rad)) * 28.0 * amp
            lift_l = max(0.0, -math.cos(rad)) * 28.0 * amp
            bob = -abs(math.sin(rad)) * 12.0 * amp
            arm_sw = -math.sin(rad) * 46.0 * amp
            joints = _offset_joints(base_idle, {
                "head": (6.0 * amp, bob),
                "neck": (5.0 * amp, bob),
                "r_sh": (4.0 * amp, bob),
                "l_sh": (4.0 * amp, bob),
                "r_el": (arm_sw * 0.65, bob + 4.0),
                "r_wr": (arm_sw, bob - 6.0),
                "l_el": (-arm_sw * 0.65, bob + 4.0),
                "l_wr": (-arm_sw, bob - 6.0),
                "r_hip": (0.0, bob * 0.8),
                "l_hip": (0.0, bob * 0.8),
                "r_kn": (stride * 0.65, -lift_r * 0.6),
                "r_an": (stride, -lift_r),
                "l_kn": (-stride * 0.65, -lift_l * 0.6),
                "l_an": (-stride, -lift_l),
            })
        elif any(k in act for k in ("kick",)):
            peak = _POSE_TEMPLATES_512["kick_strike"]
            wind = _POSE_TEMPLATES_512["guard_block"]
            if phase < 0.30:
                joints = _lerp_joints(base_idle, wind, phase / 0.30)
            elif phase < 0.62:
                joints = _lerp_joints(wind, peak, (phase - 0.30) / 0.32)
            else:
                joints = _lerp_joints(peak, base_idle, (phase - 0.62) / 0.38)
        elif any(k in act for k in ("attack", "punch", "strike", "slash")):
            if phase < 0.28:
                joints = _lerp_joints(base_idle, attack_windup, phase / 0.28)
            elif phase < 0.56:
                joints = _lerp_joints(attack_windup, attack_lunge, (phase - 0.28) / 0.28)
            elif phase < 0.78:
                joints = _lerp_joints(attack_lunge, attack_follow, (phase - 0.56) / 0.22)
            else:
                joints = _lerp_joints(attack_follow, base_idle, (phase - 0.78) / 0.22)
        elif "jump" in act:
            arc = math.sin(phase * math.pi)
            lift = -arc * 88.0
            tuck = arc * 42.0
            joints = _offset_joints(base_idle, {
                "head": (0.0, lift),
                "neck": (0.0, lift),
                "r_sh": (0.0, lift),
                "l_sh": (0.0, lift),
                "r_el": (14.0 * arc, lift - 22.0 * arc),
                "r_wr": (22.0 * arc, lift - 44.0 * arc),
                "l_el": (-14.0 * arc, lift - 18.0 * arc),
                "l_wr": (-20.0 * arc, lift - 34.0 * arc),
                "r_hip": (0.0, lift),
                "l_hip": (0.0, lift),
                "r_kn": (16.0 * arc, lift - tuck * 0.4),
                "r_an": (-6.0 * arc, lift - tuck),
                "l_kn": (-12.0 * arc, lift - tuck * 0.3),
                "l_an": (-18.0 * arc, lift - tuck * 0.8),
            })
        elif any(k in act for k in ("death", "ko")):
            peak = _POSE_TEMPLATES_512["ko_knockdown"]
            hurt = _POSE_TEMPLATES_512["hurt_pose"]
            if phase < 0.30:
                joints = _lerp_joints(base_idle, hurt, phase / 0.30)
            else:
                joints = _lerp_joints(hurt, peak, min(1.0, (phase - 0.30) / 0.60))
        elif "hurt" in act:
            hurt = _POSE_TEMPLATES_512["hurt_pose"]
            t_h = math.sin(phase * math.pi)
            joints = _lerp_joints(base_idle, hurt, t_h)
        else:
            # Subtle breathing idle
            breath = math.sin(rad) * 7.0
            joints = _offset_joints(base_idle, {
                "head": (0.0, breath),
                "neck": (0.0, breath * 0.9),
                "r_sh": (0.0, breath * 0.8),
                "l_sh": (0.0, breath * 0.8),
                "r_el": (3.0 * math.sin(rad), breath * 0.6),
                "r_wr": (5.0 * math.sin(rad), breath * 0.5),
                "l_el": (-3.0 * math.sin(rad), breath * 0.6),
                "l_wr": (-5.0 * math.sin(rad), breath * 0.5),
            })

        if mirror_x:
            joints = _mirror_template_x(joints)

        frame_p = out_dir / f"pose_{i:04d}.png"
        if str(style or "openpose").strip().lower() in ("depth", "depth_mannequin", "mannequin"):
            render_monochrome_depth_mannequin(
                "back" if fac in {"n", "back"} else act,
                frame_p,
                width=width,
                height=height,
                bg_rgb=(0, 0, 0),
                joints_512=joints,
            )
        else:
            render_openpose_skeleton(
                "back" if fac in {"n", "back"} else act,
                frame_p,
                width=width,
                height=height,
                joints_512=joints,
            )
        paths.append(frame_p)
    return paths
