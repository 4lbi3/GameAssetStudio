"""Reusable 2D skeletal animation rigs, multi-phase motion curves, FK solver, and transition blender."""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
ALLOWED_ARCHETYPES = ("humanoid", "quadruped", "flying")
ALLOWED_EASE_MODES = ("linear", "smooth", "ease_in", "ease_out", "snap")
STANDARD_ACTIONS = ("idle", "walk", "run", "attack", "hurt", "jump")
STANDARD_TRANSITIONS = ("walk_to_idle", "run_to_idle", "attack_to_idle", "hurt_to_idle", "jump_to_idle")


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write_json_atomic(path: Path, data: Any) -> None:
    from studio_runtime import resource_locks  # noqa: PLC0415

    resource_locks.atomic_write_json(path, data)


def validate_safe_id(raw: Any, field_name: str = "rig_id") -> str:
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


def sanitize_slug(name: str, fallback: str = "custom_rig") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(name or "").strip().lower()).strip("_-")
    return cleaned[:56] if cleaned else fallback


def safe_rig_dir(rigs_root: Path, rig_id: str) -> Path:
    rid = validate_safe_id(rig_id, "rig_id")
    root = rigs_root.resolve()
    target = (root / rid).resolve()
    target.relative_to(root)
    if target == root:
        raise ValueError("Invalid rig directory path")
    return target


# --- Built-in Multi-Phase Keyframe Curve Definitions ---


def _kf(
    t: float,
    phase: str,
    bones: dict[str, dict[str, float]],
    ease: str = "smooth",
    ik_targets: dict[str, list[float] | tuple[float, float]] | None = None,
) -> dict[str, Any]:
    clean_bones: dict[str, dict[str, float]] = {}
    for bid, tr in bones.items():
        clean_bones[str(bid)] = {
            "angle": round(float(tr.get("angle", 0.0)), 3),
            "dx": round(float(tr.get("dx", 0.0)), 4),
            "dy": round(float(tr.get("dy", 0.0)), 4),
            "sx": round(float(tr.get("sx", 1.0)), 4),
            "sy": round(float(tr.get("sy", 1.0)), 4),
        }
    out: dict[str, Any] = {
        "t": round(max(0.0, min(1.0, float(t))), 4),
        "phase": str(phase or "key"),
        "ease": ease if ease in ALLOWED_EASE_MODES else "smooth",
        "bones": clean_bones,
    }
    if isinstance(ik_targets, dict) and ik_targets:
        clean_ik: dict[str, list[float]] = {}
        for cname, xy in ik_targets.items():
            if isinstance(xy, (list, tuple)) and len(xy) >= 2:
                clean_ik[str(cname)] = [round(float(xy[0]), 4), round(float(xy[1]), 4)]
        if clean_ik:
            out["ik_targets"] = clean_ik
    return out


def solve_two_bone_ik(
    root_xy: tuple[float, float],
    target_xy: tuple[float, float],
    len1: float,
    len2: float,
    *,
    bend_dir: float = 1.0,
) -> tuple[float, float]:
    """Analytic 2D law-of-cosines two-bone IK returning (world_angle1_deg, local_angle2_deg) relative to +Y down."""
    l1 = max(1e-4, float(len1))
    l2 = max(1e-4, float(len2))
    dx = float(target_xy[0]) - float(root_xy[0])
    dy = float(target_xy[1]) - float(root_xy[1])
    raw_d = math.hypot(dx, dy)
    min_d = abs(l1 - l2) + 1e-4
    max_d = (l1 + l2) - 1e-4
    d = max(min_d, min(max_d, raw_d))

    base_ang = math.atan2(-dx, dy)
    cos_a = max(-1.0, min(1.0, (l1 * l1 + d * d - l2 * l2) / max(1e-6, 2.0 * l1 * d)))
    alpha = math.acos(cos_a)
    cos_b = max(-1.0, min(1.0, (l1 * l1 + l2 * l2 - d * d) / max(1e-6, 2.0 * l1 * l2)))
    beta = math.acos(cos_b)

    bsign = -1.0 if float(bend_dir) < 0.0 else 1.0
    ang1_rad = base_ang + bsign * alpha
    local_ang2_rad = -bsign * (math.pi - beta)
    return (round(math.degrees(ang1_rad), 3), round(math.degrees(local_ang2_rad), 3))


_HUMANOID_CLIPS: dict[str, dict[str, Any]] = {
    "idle": {
        "loop": True,
        "fps": 10,
        "keyframes": [
            _kf(0.0, "neutral", {
                "pelvis": {"dy": 0.0},
                "torso": {"angle": 0.0, "sx": 1.0, "sy": 1.0},
                "head": {"angle": 0.0},
                "cape_back": {"angle": 3.0},
                "front_arm": {"angle": 0.0},
                "back_arm": {"angle": 0.0},
                "weapon_socket": {"angle": 0.0},
                "shield_socket": {"angle": 0.0},
            }),
            _kf(0.5, "inhale", {
                "pelvis": {"dy": -0.012},
                "torso": {"angle": -2.0, "sx": 1.02, "sy": 0.98},
                "head": {"angle": 2.0},
                "cape_back": {"angle": 7.5},
                "front_arm": {"angle": -4.0},
                "back_arm": {"angle": 3.5},
                "weapon_socket": {"angle": -3.0},
                "shield_socket": {"angle": 2.5},
            }),
            _kf(1.0, "neutral_end", {
                "pelvis": {"dy": 0.0},
                "torso": {"angle": 0.0, "sx": 1.0, "sy": 1.0},
                "head": {"angle": 0.0},
                "cape_back": {"angle": 3.0},
                "front_arm": {"angle": 0.0},
                "back_arm": {"angle": 0.0},
                "weapon_socket": {"angle": 0.0},
                "shield_socket": {"angle": 0.0},
            }),
        ],
    },
    "walk": {
        "loop": True,
        "fps": 12,
        "keyframes": [
            _kf(0.0, "contact_right", {
                "pelvis": {"dx": 0.0, "dy": 0.008},
                "torso": {"angle": 4.0},
                "head": {"angle": -2.5},
                "cape_back": {"angle": 11.0},
                "front_leg": {"angle": -28.0},
                "back_leg": {"angle": 24.0},
                "front_arm": {"angle": 20.0},
                "back_arm": {"angle": -22.0},
                "weapon_socket": {"angle": 6.0},
                "shield_socket": {"angle": -5.0},
            }),
            _kf(0.25, "down_passing_right", {
                "pelvis": {"dx": 0.008, "dy": 0.026},
                "torso": {"angle": 2.0},
                "head": {"angle": -1.0},
                "cape_back": {"angle": 5.0},
                "front_leg": {"angle": 4.0},
                "back_leg": {"angle": -12.0, "dy": -0.014},
                "front_arm": {"angle": 2.0},
                "back_arm": {"angle": -2.0},
                "weapon_socket": {"angle": 0.0},
                "shield_socket": {"angle": 0.0},
            }),
            _kf(0.5, "contact_left", {
                "pelvis": {"dx": 0.0, "dy": 0.008},
                "torso": {"angle": 4.0},
                "head": {"angle": -2.5},
                "cape_back": {"angle": 13.0},
                "front_leg": {"angle": 24.0},
                "back_leg": {"angle": -28.0},
                "front_arm": {"angle": -24.0},
                "back_arm": {"angle": 20.0},
                "weapon_socket": {"angle": -8.0},
                "shield_socket": {"angle": 6.0},
            }),
            _kf(0.75, "up_passing_left", {
                "pelvis": {"dx": -0.006, "dy": -0.018},
                "torso": {"angle": 5.5},
                "head": {"angle": -3.0},
                "cape_back": {"angle": 8.0},
                "front_leg": {"angle": -10.0, "dy": -0.016},
                "back_leg": {"angle": 4.0},
                "front_arm": {"angle": -3.0},
                "back_arm": {"angle": 3.0},
                "weapon_socket": {"angle": 2.0},
                "shield_socket": {"angle": -2.0},
            }),
            _kf(1.0, "contact_right_loop", {
                "pelvis": {"dx": 0.0, "dy": 0.008},
                "torso": {"angle": 4.0},
                "head": {"angle": -2.5},
                "cape_back": {"angle": 11.0},
                "front_leg": {"angle": -28.0},
                "back_leg": {"angle": 24.0},
                "front_arm": {"angle": 20.0},
                "back_arm": {"angle": -22.0},
                "weapon_socket": {"angle": 6.0},
                "shield_socket": {"angle": -5.0},
            }),
        ],
    },
    "run": {
        "loop": True,
        "fps": 14,
        "keyframes": [
            _kf(0.0, "stride_right", {
                "pelvis": {"dx": 0.01, "dy": 0.015},
                "torso": {"angle": 13.0},
                "head": {"angle": -8.0},
                "cape_back": {"angle": 26.0},
                "front_leg": {"angle": -42.0},
                "back_leg": {"angle": 38.0},
                "front_arm": {"angle": 38.0},
                "back_arm": {"angle": -40.0},
                "weapon_socket": {"angle": 14.0},
            }),
            _kf(0.25, "flight_right", {
                "pelvis": {"dx": 0.02, "dy": -0.028},
                "torso": {"angle": 15.0},
                "head": {"angle": -9.0},
                "cape_back": {"angle": 32.0},
                "front_leg": {"angle": 8.0},
                "back_leg": {"angle": -18.0, "dy": -0.02},
                "front_arm": {"angle": 4.0},
                "back_arm": {"angle": -4.0},
                "weapon_socket": {"angle": 6.0},
            }),
            _kf(0.5, "stride_left", {
                "pelvis": {"dx": 0.01, "dy": 0.015},
                "torso": {"angle": 13.0},
                "head": {"angle": -8.0},
                "cape_back": {"angle": 28.0},
                "front_leg": {"angle": 38.0},
                "back_leg": {"angle": -42.0},
                "front_arm": {"angle": -42.0},
                "back_arm": {"angle": 36.0},
                "weapon_socket": {"angle": -12.0},
            }),
            _kf(0.75, "flight_left", {
                "pelvis": {"dx": 0.0, "dy": -0.026},
                "torso": {"angle": 15.0},
                "head": {"angle": -9.0},
                "cape_back": {"angle": 34.0},
                "front_leg": {"angle": -18.0, "dy": -0.02},
                "back_leg": {"angle": 8.0},
                "front_arm": {"angle": -4.0},
                "back_arm": {"angle": 4.0},
                "weapon_socket": {"angle": 0.0},
            }),
            _kf(1.0, "stride_right_loop", {
                "pelvis": {"dx": 0.01, "dy": 0.015},
                "torso": {"angle": 13.0},
                "head": {"angle": -8.0},
                "cape_back": {"angle": 26.0},
                "front_leg": {"angle": -42.0},
                "back_leg": {"angle": 38.0},
                "front_arm": {"angle": 38.0},
                "back_arm": {"angle": -40.0},
                "weapon_socket": {"angle": 14.0},
            }),
        ],
    },
    "attack": {
        "loop": False,
        "fps": 14,
        "keyframes": [
            _kf(0.0, "ready", {
                "pelvis": {"dx": 0.0, "dy": 0.0},
                "torso": {"angle": 0.0},
                "head": {"angle": 0.0},
                "front_arm": {"angle": 0.0},
                "weapon_socket": {"angle": 0.0},
                "shield_socket": {"angle": 0.0},
                "front_leg": {"angle": 0.0},
                "back_leg": {"angle": 0.0},
            }, ease="ease_in"),
            _kf(0.24, "anticipation", {
                "pelvis": {"dx": -0.032, "dy": 0.024},
                "torso": {"angle": -16.0},
                "head": {"angle": 10.0},
                "cape_back": {"angle": -8.0},
                "front_arm": {"angle": -54.0},
                "weapon_socket": {"angle": 18.0},
                "back_arm": {"angle": 22.0},
                "shield_socket": {"angle": 18.0},
                "front_leg": {"angle": -14.0},
                "back_leg": {"angle": 18.0},
            }, ease="snap"),
            _kf(0.48, "strike", {
                "pelvis": {"dx": 0.072, "dy": 0.014},
                "torso": {"angle": 19.0},
                "head": {"angle": -10.0},
                "cape_back": {"angle": 24.0},
                "front_arm": {"angle": 74.0},
                "weapon_socket": {"angle": 36.0},
                "back_arm": {"angle": -28.0},
                "shield_socket": {"angle": -22.0},
                "front_leg": {"angle": 22.0},
                "back_leg": {"angle": -28.0},
            }, ease="ease_out"),
            _kf(0.72, "follow_through", {
                "pelvis": {"dx": 0.068, "dy": 0.02},
                "torso": {"angle": 22.0},
                "head": {"angle": -11.0},
                "cape_back": {"angle": 30.0},
                "front_arm": {"angle": 86.0},
                "weapon_socket": {"angle": 34.0},
                "back_arm": {"angle": -32.0},
                "shield_socket": {"angle": -20.0},
                "front_leg": {"angle": 18.0},
                "back_leg": {"angle": -22.0},
            }, ease="smooth"),
            _kf(1.0, "recovery", {
                "pelvis": {"dx": 0.018, "dy": 0.006},
                "torso": {"angle": 5.0},
                "head": {"angle": -3.0},
                "cape_back": {"angle": 10.0},
                "front_arm": {"angle": 18.0},
                "weapon_socket": {"angle": 12.0},
                "shield_socket": {"angle": -5.0},
                "front_leg": {"angle": 4.0},
                "back_leg": {"angle": -5.0},
            }, ease="smooth"),
        ],
    },
    "hurt": {
        "loop": False,
        "fps": 12,
        "keyframes": [
            _kf(0.0, "hit_start", {"pelvis": {"dx": 0.0}, "torso": {"angle": 0.0}}, ease="snap"),
            _kf(0.28, "impact_recoil", {
                "pelvis": {"dx": -0.055, "dy": 0.018},
                "torso": {"angle": -22.0, "sx": 0.94, "sy": 1.04},
                "head": {"angle": -18.0},
                "cape_back": {"angle": -16.0},
                "front_arm": {"angle": -34.0},
                "back_arm": {"angle": 32.0},
                "weapon_socket": {"angle": -22.0},
                "front_leg": {"angle": 14.0},
                "back_leg": {"angle": -12.0},
            }, ease="ease_out"),
            _kf(1.0, "hurt_recover", {
                "pelvis": {"dx": -0.012, "dy": 0.004},
                "torso": {"angle": -5.0},
                "head": {"angle": -4.0},
                "front_arm": {"angle": -8.0},
                "back_arm": {"angle": 6.0},
            }, ease="smooth"),
        ],
    },
    "jump": {
        "loop": False,
        "fps": 12,
        "keyframes": [
            _kf(0.0, "neutral", {"pelvis": {"dy": 0.0}}, ease="ease_in"),
            _kf(0.18, "crouch_load", {
                "pelvis": {"dy": 0.036},
                "torso": {"angle": 10.0, "sx": 1.07, "sy": 0.91},
                "head": {"angle": -5.0},
                "front_leg": {"angle": -24.0},
                "back_leg": {"angle": 20.0},
                "front_arm": {"angle": -26.0},
                "back_arm": {"angle": -22.0},
            }, ease="snap"),
            _kf(0.52, "apex", {
                "pelvis": {"dx": 0.02, "dy": -0.135},
                "torso": {"angle": -4.0, "sx": 0.96, "sy": 1.05},
                "head": {"angle": 4.0},
                "cape_back": {"angle": 28.0},
                "front_leg": {"angle": -28.0},
                "back_leg": {"angle": 14.0},
                "front_arm": {"angle": 46.0},
                "back_arm": {"angle": 36.0},
            }, ease="ease_in"),
            _kf(0.84, "landing_squash", {
                "pelvis": {"dy": 0.032},
                "torso": {"angle": 8.0, "sx": 1.06, "sy": 0.93},
                "cape_back": {"angle": 12.0},
                "front_leg": {"angle": -18.0},
                "back_leg": {"angle": 16.0},
            }, ease="smooth"),
            _kf(1.0, "landed", {"pelvis": {"dy": 0.0}, "torso": {"angle": 0.0}}, ease="smooth"),
        ],
    },
}


_QUADRUPED_CLIPS: dict[str, dict[str, Any]] = {
    "idle": {
        "loop": True,
        "fps": 10,
        "keyframes": [
            _kf(0.0, "neutral", {"body": {"dy": 0.0}, "head": {"angle": 0.0}, "tail": {"angle": 0.0}}),
            _kf(0.5, "breathe", {"body": {"dy": -0.01, "sx": 1.02, "sy": 0.98}, "head": {"angle": -3.0}, "tail": {"angle": 12.0}}),
            _kf(1.0, "neutral_end", {"body": {"dy": 0.0}, "head": {"angle": 0.0}, "tail": {"angle": 0.0}}),
        ],
    },
    "walk": {
        "loop": True,
        "fps": 12,
        "keyframes": [
            _kf(0.0, "trot_a", {"body": {"dy": 0.01, "angle": 2.0}, "front_near_leg": {"angle": -26.0}, "hind_far_leg": {"angle": -24.0}, "front_far_leg": {"angle": 24.0}, "hind_near_leg": {"angle": 22.0}, "tail": {"angle": 12.0}}),
            _kf(0.25, "trot_pass_a", {"body": {"dy": -0.012}, "front_near_leg": {"angle": 4.0}, "hind_far_leg": {"angle": 4.0}, "front_far_leg": {"angle": -8.0}, "hind_near_leg": {"angle": -6.0}, "tail": {"angle": 4.0}}),
            _kf(0.5, "trot_b", {"body": {"dy": 0.01, "angle": 2.0}, "front_near_leg": {"angle": 24.0}, "hind_far_leg": {"angle": 22.0}, "front_far_leg": {"angle": -26.0}, "hind_near_leg": {"angle": -24.0}, "tail": {"angle": -10.0}}),
            _kf(0.75, "trot_pass_b", {"body": {"dy": -0.012}, "front_near_leg": {"angle": -8.0}, "hind_far_leg": {"angle": -6.0}, "front_far_leg": {"angle": 4.0}, "hind_near_leg": {"angle": 4.0}, "tail": {"angle": 4.0}}),
            _kf(1.0, "trot_a_loop", {"body": {"dy": 0.01, "angle": 2.0}, "front_near_leg": {"angle": -26.0}, "hind_far_leg": {"angle": -24.0}, "front_far_leg": {"angle": 24.0}, "hind_near_leg": {"angle": 22.0}, "tail": {"angle": 12.0}}),
        ],
    },
    "run": {
        "loop": True,
        "fps": 14,
        "keyframes": [
            _kf(0.0, "gallop_a", {"body": {"dy": -0.02, "angle": -8.0}, "head": {"angle": 6.0}, "front_near_leg": {"angle": -38.0}, "front_far_leg": {"angle": -28.0}, "hind_near_leg": {"angle": 36.0}, "hind_far_leg": {"angle": 28.0}}),
            _kf(0.5, "gallop_b", {"body": {"dy": 0.02, "angle": 10.0}, "head": {"angle": -6.0}, "front_near_leg": {"angle": 34.0}, "front_far_leg": {"angle": 24.0}, "hind_near_leg": {"angle": -34.0}, "hind_far_leg": {"angle": -24.0}}),
            _kf(1.0, "gallop_a_loop", {"body": {"dy": -0.02, "angle": -8.0}, "head": {"angle": 6.0}, "front_near_leg": {"angle": -38.0}, "front_far_leg": {"angle": -28.0}, "hind_near_leg": {"angle": 36.0}, "hind_far_leg": {"angle": 28.0}}),
        ],
    },
    "attack": {
        "loop": False,
        "fps": 14,
        "keyframes": [
            _kf(0.0, "ready", {"body": {"dx": 0.0}}, ease="ease_in"),
            _kf(0.24, "coil", {"body": {"dx": -0.04, "dy": 0.02, "angle": -10.0}, "head": {"angle": 14.0}}, ease="snap"),
            _kf(0.50, "gore_lunge", {"body": {"dx": 0.08, "dy": 0.01, "angle": 14.0}, "head": {"angle": 22.0}, "front_near_leg": {"angle": 26.0}, "hind_near_leg": {"angle": -28.0}}, ease="ease_out"),
            _kf(1.0, "recover", {"body": {"dx": 0.01, "angle": 2.0}, "head": {"angle": 3.0}}, ease="smooth"),
        ],
    },
    "hurt": {
        "loop": False,
        "fps": 12,
        "keyframes": [
            _kf(0.0, "start", {"body": {"dx": 0.0}}, ease="snap"),
            _kf(0.3, "recoil", {"body": {"dx": -0.05, "angle": -16.0}, "head": {"angle": -20.0}}, ease="ease_out"),
            _kf(1.0, "recover", {"body": {"dx": 0.0, "angle": 0.0}, "head": {"angle": 0.0}}, ease="smooth"),
        ],
    },
    "jump": {
        "loop": False,
        "fps": 12,
        "keyframes": [
            _kf(0.0, "start", {"body": {"dy": 0.0}}, ease="ease_in"),
            _kf(0.2, "crouch", {"body": {"dy": 0.035, "angle": -8.0}}, ease="snap"),
            _kf(0.55, "leap", {"body": {"dx": 0.03, "dy": -0.12, "angle": 8.0}, "front_near_leg": {"angle": -30.0}, "hind_near_leg": {"angle": 32.0}}, ease="ease_in"),
            _kf(1.0, "land", {"body": {"dy": 0.0, "angle": 0.0}}, ease="smooth"),
        ],
    },
}


_FLYING_CLIPS: dict[str, dict[str, Any]] = {
    "idle": {
        "loop": True,
        "fps": 12,
        "keyframes": [
            _kf(0.0, "wing_up", {"body": {"dy": -0.03}, "near_wing": {"angle": -36.0, "sy": 0.92}, "far_wing": {"angle": -30.0}, "tail": {"angle": 8.0}}),
            _kf(0.5, "wing_down", {"body": {"dy": 0.02}, "near_wing": {"angle": 40.0, "sy": 1.06}, "far_wing": {"angle": 32.0}, "tail": {"angle": -6.0}}),
            _kf(1.0, "wing_up_loop", {"body": {"dy": -0.03}, "near_wing": {"angle": -36.0, "sy": 0.92}, "far_wing": {"angle": -30.0}, "tail": {"angle": 8.0}}),
        ],
    },
    "walk": {
        "loop": True,
        "fps": 14,
        "keyframes": [
            _kf(0.0, "glide_up", {"body": {"dy": -0.035, "angle": 8.0}, "near_wing": {"angle": -44.0}, "far_wing": {"angle": -36.0}, "talons": {"angle": 14.0}}),
            _kf(0.5, "glide_down", {"body": {"dy": 0.025, "angle": 12.0}, "near_wing": {"angle": 46.0}, "far_wing": {"angle": 38.0}, "talons": {"angle": 20.0}}),
            _kf(1.0, "glide_up_loop", {"body": {"dy": -0.035, "angle": 8.0}, "near_wing": {"angle": -44.0}, "far_wing": {"angle": -36.0}, "talons": {"angle": 14.0}}),
        ],
    },
    "run": {
        "loop": True,
        "fps": 16,
        "keyframes": [
            _kf(0.0, "dash_up", {"body": {"dy": -0.04, "angle": 16.0}, "near_wing": {"angle": -52.0}, "far_wing": {"angle": -42.0}}),
            _kf(0.5, "dash_down", {"body": {"dy": 0.02, "angle": 20.0}, "near_wing": {"angle": 54.0}, "far_wing": {"angle": 44.0}}),
            _kf(1.0, "dash_up_loop", {"body": {"dy": -0.04, "angle": 16.0}, "near_wing": {"angle": -52.0}, "far_wing": {"angle": -42.0}}),
        ],
    },
    "attack": {
        "loop": False,
        "fps": 14,
        "keyframes": [
            _kf(0.0, "hover", {"body": {"dx": 0.0}}, ease="ease_in"),
            _kf(0.25, "pullback", {"body": {"dx": -0.04, "dy": -0.05, "angle": -14.0}, "near_wing": {"angle": -48.0}}, ease="snap"),
            _kf(0.52, "swoop_strike", {"body": {"dx": 0.09, "dy": 0.04, "angle": 22.0}, "near_wing": {"angle": 50.0}, "talons": {"angle": -32.0}}, ease="ease_out"),
            _kf(1.0, "hover_recover", {"body": {"dx": 0.01, "dy": -0.01, "angle": 2.0}}, ease="smooth"),
        ],
    },
    "hurt": {
        "loop": False,
        "fps": 12,
        "keyframes": [
            _kf(0.0, "start", {"body": {"dx": 0.0}}, ease="snap"),
            _kf(0.3, "buffet", {"body": {"dx": -0.05, "dy": -0.02, "angle": -22.0}, "near_wing": {"angle": -52.0}, "far_wing": {"angle": 40.0}}, ease="ease_out"),
            _kf(1.0, "recover", {"body": {"dx": 0.0, "dy": 0.0, "angle": 0.0}}, ease="smooth"),
        ],
    },
    "jump": {
        "loop": False,
        "fps": 14,
        "keyframes": [
            _kf(0.0, "start", {"body": {"dy": 0.0}}, ease="ease_in"),
            _kf(0.45, "gust_surge", {"body": {"dy": -0.14, "angle": -12.0}, "near_wing": {"angle": 56.0}, "far_wing": {"angle": 48.0}}, ease="ease_out"),
            _kf(1.0, "settle", {"body": {"dy": -0.02, "angle": 0.0}}, ease="smooth"),
        ],
    },
}


_HUMANOID_15BONE_CLIPS: dict[str, dict[str, Any]] = {
    "idle": {
        "loop": True,
        "fps": 10,
        "keyframes": [
            _kf(0.0, "neutral", {
                "pelvis": {"dy": 0.0},
                "torso": {"angle": 0.0, "sx": 1.0, "sy": 1.0},
                "chest": {"angle": 0.0},
                "head": {"angle": 0.0},
                "front_upper_arm": {"angle": -6.0},
                "front_forearm": {"angle": 12.0},
                "back_upper_arm": {"angle": 6.0},
                "back_forearm": {"angle": 10.0},
                "weapon_socket": {"angle": 4.0},
                "shield_socket": {"angle": 0.0},
            }, ik_targets={"front_leg": (0.55, 0.90), "back_leg": (0.45, 0.90)}),
            _kf(0.5, "inhale", {
                "pelvis": {"dy": -0.010},
                "torso": {"angle": -2.0, "sx": 1.02, "sy": 0.985},
                "chest": {"angle": -1.5, "sx": 1.01, "sy": 0.99},
                "head": {"angle": 2.0},
                "front_upper_arm": {"angle": -9.0},
                "front_forearm": {"angle": 15.0},
                "back_upper_arm": {"angle": 9.0},
                "back_forearm": {"angle": 12.0},
                "weapon_socket": {"angle": 2.0},
                "shield_socket": {"angle": 2.5},
            }, ik_targets={"front_leg": (0.55, 0.90), "back_leg": (0.45, 0.90)}),
            _kf(1.0, "neutral_end", {
                "pelvis": {"dy": 0.0},
                "torso": {"angle": 0.0, "sx": 1.0, "sy": 1.0},
                "chest": {"angle": 0.0},
                "head": {"angle": 0.0},
                "front_upper_arm": {"angle": -6.0},
                "front_forearm": {"angle": 12.0},
                "back_upper_arm": {"angle": 6.0},
                "back_forearm": {"angle": 10.0},
                "weapon_socket": {"angle": 4.0},
                "shield_socket": {"angle": 0.0},
            }, ik_targets={"front_leg": (0.55, 0.90), "back_leg": (0.45, 0.90)}),
        ],
    },
    "walk": {
        "loop": True,
        "fps": 12,
        "keyframes": [
            _kf(0.0, "contact_right", {
                "pelvis": {"dx": 0.0, "dy": 0.006},
                "torso": {"angle": 4.0},
                "chest": {"angle": 2.0},
                "head": {"angle": -3.0},
                "front_upper_arm": {"angle": 18.0},
                "front_forearm": {"angle": 14.0},
                "back_upper_arm": {"angle": -22.0},
                "back_forearm": {"angle": 18.0},
                "weapon_socket": {"angle": 8.0},
                "shield_socket": {"angle": -4.0},
            }, ik_targets={"front_leg": (0.59, 0.90), "back_leg": (0.41, 0.90)}),
            _kf(0.25, "down_passing_right", {
                "pelvis": {"dx": 0.006, "dy": 0.020},
                "torso": {"angle": 2.0},
                "chest": {"angle": 1.0},
                "head": {"angle": -1.5},
                "front_upper_arm": {"angle": 3.0},
                "front_forearm": {"angle": 16.0},
                "back_upper_arm": {"angle": -3.0},
                "back_forearm": {"angle": 16.0},
            }, ik_targets={"front_leg": (0.52, 0.90), "back_leg": (0.48, 0.84)}),
            _kf(0.5, "contact_left", {
                "pelvis": {"dx": 0.0, "dy": 0.006},
                "torso": {"angle": 4.0},
                "chest": {"angle": 2.0},
                "head": {"angle": -3.0},
                "front_upper_arm": {"angle": -22.0},
                "front_forearm": {"angle": 18.0},
                "back_upper_arm": {"angle": 18.0},
                "back_forearm": {"angle": 14.0},
                "weapon_socket": {"angle": -6.0},
                "shield_socket": {"angle": 6.0},
            }, ik_targets={"front_leg": (0.41, 0.90), "back_leg": (0.59, 0.90)}),
            _kf(0.75, "up_passing_left", {
                "pelvis": {"dx": -0.005, "dy": -0.012},
                "torso": {"angle": 5.0},
                "chest": {"angle": 2.0},
                "head": {"angle": -3.5},
                "front_upper_arm": {"angle": -4.0},
                "front_forearm": {"angle": 16.0},
                "back_upper_arm": {"angle": 4.0},
                "back_forearm": {"angle": 16.0},
            }, ik_targets={"front_leg": (0.50, 0.84), "back_leg": (0.51, 0.90)}),
            _kf(1.0, "contact_right_loop", {
                "pelvis": {"dx": 0.0, "dy": 0.006},
                "torso": {"angle": 4.0},
                "chest": {"angle": 2.0},
                "head": {"angle": -3.0},
                "front_upper_arm": {"angle": 18.0},
                "front_forearm": {"angle": 14.0},
                "back_upper_arm": {"angle": -22.0},
                "back_forearm": {"angle": 18.0},
                "weapon_socket": {"angle": 8.0},
                "shield_socket": {"angle": -4.0},
            }, ik_targets={"front_leg": (0.59, 0.90), "back_leg": (0.41, 0.90)}),
        ],
    },
    "run": {
        "loop": True,
        "fps": 14,
        "keyframes": [
            _kf(0.0, "stride_right", {
                "pelvis": {"dx": 0.01, "dy": 0.015},
                "torso": {"angle": 11.0},
                "chest": {"angle": 6.0},
                "head": {"angle": -9.0},
                "front_upper_arm": {"angle": 34.0},
                "front_forearm": {"angle": 32.0},
                "back_upper_arm": {"angle": -36.0},
                "back_forearm": {"angle": 28.0},
            }, ik_targets={"front_leg": (0.64, 0.90), "back_leg": (0.36, 0.89)}),
            _kf(0.25, "flight_right", {
                "pelvis": {"dx": 0.018, "dy": -0.020},
                "torso": {"angle": 13.0},
                "chest": {"angle": 6.0},
                "head": {"angle": -10.0},
                "front_upper_arm": {"angle": 5.0},
                "front_forearm": {"angle": 26.0},
                "back_upper_arm": {"angle": -5.0},
                "back_forearm": {"angle": 26.0},
            }, ik_targets={"front_leg": (0.54, 0.87), "back_leg": (0.45, 0.80)}),
            _kf(0.5, "stride_left", {
                "pelvis": {"dx": 0.01, "dy": 0.015},
                "torso": {"angle": 11.0},
                "chest": {"angle": 6.0},
                "head": {"angle": -9.0},
                "front_upper_arm": {"angle": -36.0},
                "front_forearm": {"angle": 28.0},
                "back_upper_arm": {"angle": 34.0},
                "back_forearm": {"angle": 32.0},
            }, ik_targets={"front_leg": (0.36, 0.89), "back_leg": (0.64, 0.90)}),
            _kf(0.75, "flight_left", {
                "pelvis": {"dx": 0.0, "dy": -0.018},
                "torso": {"angle": 13.0},
                "chest": {"angle": 6.0},
                "head": {"angle": -10.0},
                "front_upper_arm": {"angle": -5.0},
                "front_forearm": {"angle": 26.0},
                "back_upper_arm": {"angle": 5.0},
                "back_forearm": {"angle": 26.0},
            }, ik_targets={"front_leg": (0.45, 0.80), "back_leg": (0.54, 0.87)}),
            _kf(1.0, "stride_right_loop", {
                "pelvis": {"dx": 0.01, "dy": 0.015},
                "torso": {"angle": 11.0},
                "chest": {"angle": 6.0},
                "head": {"angle": -9.0},
                "front_upper_arm": {"angle": 34.0},
                "front_forearm": {"angle": 32.0},
                "back_upper_arm": {"angle": -36.0},
                "back_forearm": {"angle": 28.0},
            }, ik_targets={"front_leg": (0.64, 0.90), "back_leg": (0.36, 0.89)}),
        ],
    },
    "attack": {
        "loop": False,
        "fps": 14,
        "keyframes": [
            _kf(0.0, "ready", {
                "pelvis": {"dx": 0.0, "dy": 0.0},
                "torso": {"angle": 0.0},
                "chest": {"angle": 0.0},
                "head": {"angle": 0.0},
                "front_upper_arm": {"angle": -6.0},
                "front_forearm": {"angle": 12.0},
                "weapon_socket": {"angle": 4.0},
            }, ease="ease_in", ik_targets={"front_leg": (0.55, 0.90), "back_leg": (0.45, 0.90)}),
            _kf(0.24, "anticipation", {
                "pelvis": {"dx": -0.028, "dy": 0.022},
                "torso": {"angle": -12.0},
                "chest": {"angle": -8.0},
                "head": {"angle": 8.0},
                "front_upper_arm": {"angle": -52.0},
                "front_forearm": {"angle": -18.0},
                "weapon_socket": {"angle": 18.0},
                "back_upper_arm": {"angle": 18.0},
                "shield_socket": {"angle": 14.0},
            }, ease="snap", ik_targets={"front_leg": (0.52, 0.90), "back_leg": (0.40, 0.90)}),
            _kf(0.48, "strike", {
                "pelvis": {"dx": 0.064, "dy": 0.014},
                "torso": {"angle": 14.0},
                "chest": {"angle": 10.0},
                "head": {"angle": -10.0},
                "front_upper_arm": {"angle": 58.0},
                "front_forearm": {"angle": 24.0},
                "weapon_socket": {"angle": 34.0},
                "back_upper_arm": {"angle": -24.0},
                "shield_socket": {"angle": -18.0},
            }, ease="ease_out", ik_targets={"front_leg": (0.64, 0.90), "back_leg": (0.40, 0.90)}),
            _kf(0.74, "follow_through", {
                "pelvis": {"dx": 0.056, "dy": 0.018},
                "torso": {"angle": 16.0},
                "chest": {"angle": 10.0},
                "head": {"angle": -10.0},
                "front_upper_arm": {"angle": 66.0},
                "front_forearm": {"angle": 20.0},
                "weapon_socket": {"angle": 28.0},
                "back_upper_arm": {"angle": -26.0},
            }, ease="smooth", ik_targets={"front_leg": (0.62, 0.90), "back_leg": (0.41, 0.90)}),
            _kf(1.0, "recovery", {
                "pelvis": {"dx": 0.014, "dy": 0.005},
                "torso": {"angle": 4.0},
                "chest": {"angle": 2.0},
                "head": {"angle": -2.0},
                "front_upper_arm": {"angle": 12.0},
                "front_forearm": {"angle": 10.0},
                "weapon_socket": {"angle": 8.0},
            }, ease="smooth", ik_targets={"front_leg": (0.55, 0.90), "back_leg": (0.45, 0.90)}),
        ],
    },
    "hurt": {
        "loop": False,
        "fps": 12,
        "keyframes": [
            _kf(0.0, "hit_start", {"pelvis": {"dx": 0.0}, "torso": {"angle": 0.0}}, ease="snap",
                ik_targets={"front_leg": (0.55, 0.90), "back_leg": (0.45, 0.90)}),
            _kf(0.28, "impact_recoil", {
                "pelvis": {"dx": -0.048, "dy": 0.018},
                "torso": {"angle": -18.0, "sx": 0.95, "sy": 1.03},
                "chest": {"angle": -10.0},
                "head": {"angle": -14.0},
                "front_upper_arm": {"angle": -28.0},
                "front_forearm": {"angle": -10.0},
                "back_upper_arm": {"angle": 24.0},
            }, ease="ease_out", ik_targets={"front_leg": (0.52, 0.90), "back_leg": (0.42, 0.90)}),
            _kf(1.0, "hurt_recover", {
                "pelvis": {"dx": -0.010, "dy": 0.004},
                "torso": {"angle": -4.0},
                "chest": {"angle": -2.0},
                "head": {"angle": -3.0},
            }, ease="smooth", ik_targets={"front_leg": (0.55, 0.90), "back_leg": (0.45, 0.90)}),
        ],
    },
    "jump": {
        "loop": False,
        "fps": 12,
        "keyframes": [
            _kf(0.0, "neutral", {"pelvis": {"dy": 0.0}}, ease="ease_in",
                ik_targets={"front_leg": (0.55, 0.90), "back_leg": (0.45, 0.90)}),
            _kf(0.20, "crouch_load", {
                "pelvis": {"dy": 0.040},
                "torso": {"angle": 8.0, "sx": 1.06, "sy": 0.92},
                "chest": {"angle": 4.0},
                "head": {"angle": -6.0},
                "front_upper_arm": {"angle": -22.0},
                "back_upper_arm": {"angle": -18.0},
            }, ease="snap", ik_targets={"front_leg": (0.55, 0.90), "back_leg": (0.45, 0.90)}),
            _kf(0.52, "apex", {
                "pelvis": {"dx": 0.02, "dy": -0.12},
                "torso": {"angle": -4.0, "sx": 0.97, "sy": 1.04},
                "head": {"angle": 4.0},
                "front_upper_arm": {"angle": 42.0},
                "back_upper_arm": {"angle": 32.0},
            }, ease="ease_in", ik_targets={"front_leg": (0.58, 0.76), "back_leg": (0.43, 0.78)}),
            _kf(0.84, "landing_squash", {
                "pelvis": {"dy": 0.036},
                "torso": {"angle": 7.0, "sx": 1.05, "sy": 0.94},
            }, ease="smooth", ik_targets={"front_leg": (0.56, 0.90), "back_leg": (0.44, 0.90)}),
            _kf(1.0, "landed", {"pelvis": {"dy": 0.0}, "torso": {"angle": 0.0}}, ease="smooth",
                ik_targets={"front_leg": (0.55, 0.90), "back_leg": (0.45, 0.90)}),
        ],
    },
}


BUILTIN_RIGS: dict[str, dict[str, Any]] = {
    "humanoid_standard": {
        "id": "humanoid_standard",
        "name": "Humanoid Hero Standard Rig",
        "archetype": "humanoid",
        "description": "Articulated 11-bone 2D humanoid rig with torso lean, opposing limbs, cape lag, and weapon/shield sockets.",
        "is_builtin": True,
        "floor_y": 0.90,
        "bones": [
            {"id": "root", "parent": None, "x": 0.50, "y": 0.90, "z": 0, "length": 0.08},
            {"id": "pelvis", "parent": "root", "x": 0.50, "y": 0.60, "z": 35, "length": 0.08},
            {"id": "back_leg", "parent": "pelvis", "x": 0.45, "y": 0.62, "z": 28, "length": 0.24},
            {"id": "front_leg", "parent": "pelvis", "x": 0.55, "y": 0.62, "z": 42, "length": 0.24},
            {"id": "torso", "parent": "pelvis", "x": 0.50, "y": 0.56, "z": 45, "length": 0.22},
            {"id": "cape_back", "parent": "torso", "x": 0.46, "y": 0.38, "z": 12, "length": 0.34},
            {"id": "head", "parent": "torso", "x": 0.50, "y": 0.32, "z": 58, "length": 0.16},
            {"id": "back_arm", "parent": "torso", "x": 0.43, "y": 0.40, "z": 20, "length": 0.18},
            {"id": "shield_socket", "parent": "back_arm", "x": 0.36, "y": 0.52, "z": 52, "length": 0.14},
            {"id": "front_arm", "parent": "torso", "x": 0.56, "y": 0.40, "z": 64, "length": 0.18},
            {"id": "weapon_socket", "parent": "front_arm", "x": 0.63, "y": 0.52, "z": 74, "length": 0.22},
        ],
        "z_overrides": {
            "n": {"cape_back": 85, "shield_socket": 24, "front_arm": 32, "weapon_socket": 36},
            "ne": {"cape_back": 78, "weapon_socket": 68},
            "nw": {"cape_back": 78, "weapon_socket": 68},
        },
        "clips": copy.deepcopy(_HUMANOID_CLIPS),
    },
    "humanoid_15bone_ik": {
        "id": "humanoid_15bone_ik",
        "name": "Humanoid 15-Bone IK (2-Segment Limbs + Floor Clamp)",
        "archetype": "humanoid",
        "description": "15-bone production humanoid rig with two-segment arms/legs, analytic 2-bone knee/elbow IK, and stance floor clamping.",
        "is_builtin": True,
        "floor_y": 0.90,
        "ik_chains": {
            "front_leg": {"upper": "front_thigh", "lower": "front_shin", "bend_dir": -1.0},
            "back_leg": {"upper": "back_thigh", "lower": "back_shin", "bend_dir": -1.0},
            "front_arm": {"upper": "front_upper_arm", "lower": "front_forearm", "bend_dir": 1.0},
        },
        "bones": [
            {"id": "root", "parent": None, "x": 0.50, "y": 0.90, "z": 0, "length": 0.06},
            {"id": "pelvis", "parent": "root", "x": 0.50, "y": 0.58, "z": 35, "length": 0.06},
            {"id": "torso", "parent": "pelvis", "x": 0.50, "y": 0.54, "z": 45, "length": 0.12},
            {"id": "chest", "parent": "torso", "x": 0.50, "y": 0.40, "z": 48, "length": 0.14},
            {"id": "head", "parent": "chest", "x": 0.50, "y": 0.28, "z": 58, "length": 0.15},
            {"id": "back_upper_arm", "parent": "chest", "x": 0.43, "y": 0.38, "z": 20, "length": 0.12},
            {"id": "back_forearm", "parent": "back_upper_arm", "x": 0.39, "y": 0.49, "z": 24, "length": 0.11},
            {"id": "shield_socket", "parent": "back_forearm", "x": 0.36, "y": 0.58, "z": 52, "length": 0.12},
            {"id": "back_thigh", "parent": "pelvis", "x": 0.46, "y": 0.61, "z": 28, "length": 0.15},
            {"id": "back_shin", "parent": "back_thigh", "x": 0.45, "y": 0.76, "z": 30, "length": 0.14},
            {"id": "front_thigh", "parent": "pelvis", "x": 0.54, "y": 0.61, "z": 42, "length": 0.15},
            {"id": "front_shin", "parent": "front_thigh", "x": 0.55, "y": 0.76, "z": 44, "length": 0.14},
            {"id": "front_upper_arm", "parent": "chest", "x": 0.56, "y": 0.38, "z": 64, "length": 0.12},
            {"id": "front_forearm", "parent": "front_upper_arm", "x": 0.60, "y": 0.49, "z": 68, "length": 0.11},
            {"id": "weapon_socket", "parent": "front_forearm", "x": 0.63, "y": 0.58, "z": 74, "length": 0.20},
        ],
        "z_overrides": {
            "n": {
                "shield_socket": 24,
                "front_upper_arm": 32,
                "front_forearm": 34,
                "weapon_socket": 36,
            },
            "ne": {"weapon_socket": 68},
            "nw": {"weapon_socket": 68},
        },
        "clips": copy.deepcopy(_HUMANOID_15BONE_CLIPS),
    },
    "quadruped_standard": {
        "id": "quadruped_standard",
        "name": "Quadruped Beast Standard Rig",
        "archetype": "quadruped",
        "description": "Four-legged beast/mount rig with diagonal trot phases, gallop lunge, head gore, and tail follow-through.",
        "is_builtin": True,
        "bones": [
            {"id": "root", "parent": None, "x": 0.50, "y": 0.88, "z": 0, "length": 0.08},
            {"id": "body", "parent": "root", "x": 0.50, "y": 0.56, "z": 40, "length": 0.30},
            {"id": "head", "parent": "body", "x": 0.68, "y": 0.48, "z": 55, "length": 0.16},
            {"id": "tail", "parent": "body", "x": 0.28, "y": 0.50, "z": 18, "length": 0.18},
            {"id": "hind_far_leg", "parent": "body", "x": 0.34, "y": 0.62, "z": 22, "length": 0.22},
            {"id": "front_far_leg", "parent": "body", "x": 0.62, "y": 0.62, "z": 24, "length": 0.22},
            {"id": "hind_near_leg", "parent": "body", "x": 0.38, "y": 0.64, "z": 48, "length": 0.22},
            {"id": "front_near_leg", "parent": "body", "x": 0.66, "y": 0.64, "z": 50, "length": 0.22},
            {"id": "saddle_armor", "parent": "body", "x": 0.48, "y": 0.46, "z": 58, "length": 0.16},
        ],
        "z_overrides": {"n": {"tail": 70, "head": 20}},
        "clips": copy.deepcopy(_QUADRUPED_CLIPS),
    },
    "flying_standard": {
        "id": "flying_standard",
        "name": "Flying Winged Creature Rig",
        "archetype": "flying",
        "description": "Aerial sprite rig with symmetric downstroke/upstroke wing flapping, talon strike, and tail rudder.",
        "is_builtin": True,
        "bones": [
            {"id": "root", "parent": None, "x": 0.50, "y": 0.88, "z": 0, "length": 0.08},
            {"id": "body", "parent": "root", "x": 0.50, "y": 0.50, "z": 40, "length": 0.22},
            {"id": "far_wing", "parent": "body", "x": 0.46, "y": 0.44, "z": 20, "length": 0.30},
            {"id": "tail", "parent": "body", "x": 0.30, "y": 0.56, "z": 25, "length": 0.18},
            {"id": "talons", "parent": "body", "x": 0.52, "y": 0.66, "z": 46, "length": 0.14},
            {"id": "head", "parent": "body", "x": 0.60, "y": 0.42, "z": 54, "length": 0.14},
            {"id": "near_wing", "parent": "body", "x": 0.48, "y": 0.46, "z": 66, "length": 0.32},
        ],
        "z_overrides": {"n": {"tail": 70, "head": 22}},
        "clips": copy.deepcopy(_FLYING_CLIPS),
    },
}


def _ease_weight(u: float, mode: str) -> float:
    x = max(0.0, min(1.0, float(u)))
    if mode == "linear":
        return x
    if mode == "ease_in":
        return x * x * (2.0 - x * 0.4) / 1.6
    if mode == "ease_out":
        return 1.0 - (1.0 - x) ** 2.4
    if mode == "snap":
        return min(1.0, (x ** 0.55) * 1.04) if x < 0.88 else 1.0
    # smooth Hermite
    return x * x * (3.0 - 2.0 * x)


def validate_rig_definition(rig: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize bone hierarchy, cycle freedom, and keyframe clips."""
    if not isinstance(rig, dict):
        raise ValueError("Rig definition must be an object")
    rid = validate_safe_id(rig.get("id") or "custom_rig", "rig_id")
    name = str(rig.get("name") or rid).strip()
    archetype = str(rig.get("archetype") or "humanoid").strip().lower()
    if archetype not in ALLOWED_ARCHETYPES:
        raise ValueError(f"Unsupported archetype {archetype!r}; allowed: {ALLOWED_ARCHETYPES}")

    bones_in = rig.get("bones")
    if not isinstance(bones_in, list) or not bones_in:
        raise ValueError("Rig requires a non-empty bones list")

    bones_out: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    parent_map: dict[str, str | None] = {}
    for b in bones_in:
        if not isinstance(b, dict):
            raise ValueError("Each bone entry must be an object")
        bid = validate_safe_id(b.get("id"), "bone.id")
        if bid in seen_ids:
            raise ValueError(f"Duplicate bone id: {bid}")
        seen_ids.add(bid)
        par_raw = b.get("parent")
        par = validate_safe_id(par_raw, "bone.parent") if par_raw is not None and str(par_raw).strip() else None
        parent_map[bid] = par
        bones_out.append({
            "id": bid,
            "parent": par,
            "x": round(max(0.0, min(1.0, float(b.get("x", 0.5)))), 4),
            "y": round(max(0.0, min(1.0, float(b.get("y", 0.5)))), 4),
            "z": int(b.get("z", 40)),
            "length": round(max(0.02, min(0.8, float(b.get("length", 0.16)))), 4),
        })

    # Verify all parents exist and hierarchy is acyclic
    for bid, par in parent_map.items():
        if par is not None and par not in seen_ids:
            raise ValueError(f"Bone `{bid}` references unknown parent `{par}`")
        cur = par
        visited = {bid}
        while cur is not None:
            if cur in visited:
                raise ValueError(f"Cycle detected in bone hierarchy at `{cur}`")
            visited.add(cur)
            cur = parent_map.get(cur)

    clips_in = rig.get("clips") if isinstance(rig.get("clips"), dict) else {}
    clips_out: dict[str, dict[str, Any]] = {}
    for cname, cdata in clips_in.items():
        if not isinstance(cdata, dict):
            continue
        kfs_raw = cdata.get("keyframes") or []
        kfs_norm: list[dict[str, Any]] = []
        for k in kfs_raw:
            if not isinstance(k, dict):
                continue
            kfs_norm.append(_kf(
                float(k.get("t", 0.0)),
                str(k.get("phase") or "key"),
                k.get("bones") if isinstance(k.get("bones"), dict) else {},
                str(k.get("ease") or "smooth"),
                k.get("ik_targets") if isinstance(k.get("ik_targets"), dict) else None,
            ))
        kfs_norm.sort(key=lambda r: r["t"])
        if kfs_norm:
            clips_out[str(cname).strip().lower()] = {
                "loop": bool(cdata.get("loop", cname in ("idle", "walk", "run"))),
                "fps": max(4, min(60, int(cdata.get("fps") or 12))),
                "keyframes": kfs_norm,
            }

    out_rig: dict[str, Any] = {
        "schema_version": 1,
        "id": rid,
        "name": name,
        "archetype": archetype,
        "description": str(rig.get("description") or "").strip(),
        "is_builtin": bool(rig.get("is_builtin", False)),
        "bones": bones_out,
        "z_overrides": copy.deepcopy(rig.get("z_overrides") or {}),
        "clips": clips_out,
    }
    if "floor_y" in rig and rig.get("floor_y") is not None:
        out_rig["floor_y"] = round(max(0.5, min(1.0, float(rig["floor_y"]))), 4)
    if isinstance(rig.get("ik_chains"), dict):
        out_rig["ik_chains"] = copy.deepcopy(rig["ik_chains"])
    return out_rig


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


def _apply_mat(m: tuple[float, float, float, float, float, float], x: float, y: float) -> tuple[float, float]:
    a, b, tx, c, d, ty = m
    return (a * x + b * y + tx, c * x + d * y + ty)


def _local_bone_matrix(
    px: float,
    py: float,
    dx: float,
    dy: float,
    angle_deg: float,
    sx: float,
    sy: float,
) -> tuple[float, float, float, float, float, float]:
    rad = math.radians(angle_deg)
    cs = math.cos(rad)
    sn = math.sin(rad)
    # Translate(px+dx, py+dy) @ Rotate(angle) @ Scale(sx, sy) @ Translate(-px, -py)
    a = cs * sx
    b = -sn * sy
    c = sn * sx
    d = cs * sy
    tx = (px + dx) - (a * px + b * py)
    ty = (py + dy) - (c * px + d * py)
    return (a, b, tx, c, d, ty)


def _interpolate_clip_bones(clip: dict[str, Any], t: float) -> dict[str, dict[str, float]]:
    kfs = clip.get("keyframes") or []
    if not kfs:
        return {}
    loop = bool(clip.get("loop", True))
    tt = (float(t) % 1.0) if (loop and float(t) != 1.0) else max(0.0, min(1.0, float(t)))
    if tt <= kfs[0]["t"] or len(kfs) == 1:
        return copy.deepcopy(kfs[0]["bones"])
    if tt >= kfs[-1]["t"]:
        return copy.deepcopy(kfs[-1]["bones"])

    k0, k1 = kfs[0], kfs[-1]
    for idx in range(len(kfs) - 1):
        if kfs[idx]["t"] <= tt <= kfs[idx + 1]["t"]:
            k0, k1 = kfs[idx], kfs[idx + 1]
            break

    span = max(1e-6, float(k1["t"]) - float(k0["t"]))
    u = (tt - float(k0["t"])) / span
    w = _ease_weight(u, str(k0.get("ease") or "smooth"))

    all_bids = set(k0.get("bones", {}).keys()) | set(k1.get("bones", {}).keys())
    out: dict[str, dict[str, float]] = {}
    for bid in all_bids:
        b0 = k0.get("bones", {}).get(bid, {})
        b1 = k1.get("bones", {}).get(bid, {})
        out[bid] = {
            "angle": float(b0.get("angle", 0.0)) + (float(b1.get("angle", 0.0)) - float(b0.get("angle", 0.0))) * w,
            "dx": float(b0.get("dx", 0.0)) + (float(b1.get("dx", 0.0)) - float(b0.get("dx", 0.0))) * w,
            "dy": float(b0.get("dy", 0.0)) + (float(b1.get("dy", 0.0)) - float(b0.get("dy", 0.0))) * w,
            "sx": float(b0.get("sx", 1.0)) + (float(b1.get("sx", 1.0)) - float(b0.get("sx", 1.0))) * w,
            "sy": float(b0.get("sy", 1.0)) + (float(b1.get("sy", 1.0)) - float(b0.get("sy", 1.0))) * w,
        }
    return out


def _interpolate_ik_targets(clip: dict[str, Any], t: float) -> dict[str, tuple[float, float]]:
    kfs = clip.get("keyframes") or []
    if not kfs:
        return {}
    loop = bool(clip.get("loop", True))
    tt = (float(t) % 1.0) if (loop and float(t) != 1.0) else max(0.0, min(1.0, float(t)))
    if tt <= kfs[0]["t"] or len(kfs) == 1:
        raw = kfs[0].get("ik_targets") or {}
        return {k: (float(v[0]), float(v[1])) for k, v in raw.items() if isinstance(v, (list, tuple)) and len(v) >= 2}
    if tt >= kfs[-1]["t"]:
        raw = kfs[-1].get("ik_targets") or {}
        return {k: (float(v[0]), float(v[1])) for k, v in raw.items() if isinstance(v, (list, tuple)) and len(v) >= 2}

    k0, k1 = kfs[0], kfs[-1]
    for idx in range(len(kfs) - 1):
        if kfs[idx]["t"] <= tt <= kfs[idx + 1]["t"]:
            k0, k1 = kfs[idx], kfs[idx + 1]
            break
    span = max(1e-6, float(k1["t"]) - float(k0["t"]))
    u = (tt - float(k0["t"])) / span
    w = _ease_weight(u, str(k0.get("ease") or "smooth"))

    t0 = k0.get("ik_targets") or {}
    t1 = k1.get("ik_targets") or {}
    out: dict[str, tuple[float, float]] = {}
    for cid in set(t0.keys()) | set(t1.keys()):
        if cid in t0 and cid in t1:
            p0, p1 = t0[cid], t1[cid]
            out[cid] = (
                float(p0[0]) + (float(p1[0]) - float(p0[0])) * w,
                float(p0[1]) + (float(p1[1]) - float(p0[1])) * w,
            )
        elif cid in t0:
            out[cid] = (float(t0[cid][0]), float(t0[cid][1]))
        elif cid in t1:
            out[cid] = (float(t1[cid][0]), float(t1[cid][1]))
    return out


def synthesize_transition_clip(
    rig: dict[str, Any],
    from_action: str,
    to_action: str = "idle",
    *,
    fps: int = 12,
    ease_mode: str = "smooth",
) -> dict[str, Any]:
    """Generate a smooth Hermite-blended transition clip from end of from_action to start of to_action."""
    clips = rig.get("clips") or {}
    fa = str(from_action or "attack").strip().lower()
    ta = str(to_action or "idle").strip().lower()
    src_clip = clips.get(fa) or clips.get("idle") or next(iter(clips.values()))
    dst_clip = clips.get(ta) or clips.get("idle") or next(iter(clips.values()))

    start_bones = _interpolate_clip_bones(src_clip, 1.0)
    end_bones = _interpolate_clip_bones(dst_clip, 0.0)
    mid_bones: dict[str, dict[str, float]] = {}
    all_bids = set(start_bones.keys()) | set(end_bones.keys())
    for bid in all_bids:
        sb = start_bones.get(bid, {})
        eb = end_bones.get(bid, {})
        # Subtle anticipation-free damped settle at midpoint
        mid_bones[bid] = {
            "angle": float(sb.get("angle", 0.0)) * 0.42 + float(eb.get("angle", 0.0)) * 0.58,
            "dx": float(sb.get("dx", 0.0)) * 0.42 + float(eb.get("dx", 0.0)) * 0.58,
            "dy": (float(sb.get("dy", 0.0)) * 0.42 + float(eb.get("dy", 0.0)) * 0.58) + 0.008,
            "sx": float(sb.get("sx", 1.0)) * 0.45 + float(eb.get("sx", 1.0)) * 0.55,
            "sy": float(sb.get("sy", 1.0)) * 0.45 + float(eb.get("sy", 1.0)) * 0.55,
        }

    return {
        "loop": False,
        "fps": max(4, min(60, int(fps))),
        "transition": {"from": fa, "to": ta},
        "keyframes": [
            _kf(0.0, f"{fa}_end", start_bones, ease=ease_mode),
            _kf(0.5, f"{fa}_to_{ta}_settle", mid_bones, ease="smooth"),
            _kf(1.0, f"{ta}_start", end_bones, ease="smooth"),
        ],
    }


def evaluate_rig_pose(
    rig: dict[str, Any],
    action: str,
    t: float,
    *,
    direction: str = "e",
    custom_clip: dict[str, Any] | None = None,
    bone_overrides: dict[str, list[float]] | None = None,
    allow_direction_squash: bool = False,
) -> dict[str, dict[str, Any]]:
    """Run Forward Kinematics + analytic 2-bone IK & floor clamping for every bone in rig at normalized phase t in [0, 1]."""
    act = str(action or "idle").strip().lower()
    if custom_clip is not None:
        clip = custom_clip
    elif act in (rig.get("clips") or {}):
        clip = rig["clips"][act]
    elif "_to_" in act:
        fa, ta = act.split("_to_", 1)
        clip = synthesize_transition_clip(rig, fa, ta)
    else:
        clip = (rig.get("clips") or {}).get("idle") or {"loop": True, "keyframes": [_kf(0.0, "neutral", {})]}

    local_pose = _interpolate_clip_bones(clip, t)
    ik_targets = _interpolate_ik_targets(clip, t)
    ik_chains = rig.get("ik_chains") if isinstance(rig.get("ik_chains"), dict) else {}
    upper_to_chain = {
        str(ch.get("upper")): (cname, ch)
        for cname, ch in ik_chains.items()
        if isinstance(ch, dict) and ch.get("upper") and ch.get("lower") and cname in ik_targets
    }
    floor_y = float(rig.get("floor_y") or 0.90)

    d = str(direction or "e").strip().lower()
    flip_sign = -1.0 if d in ("w", "nw", "sw") else 1.0
    if allow_direction_squash:
        depth_scale = 0.65 if d in ("s", "n") else (0.85 if d in ("se", "sw", "ne", "nw") else 1.0)
        ang_dir_scale = 0.75 if d in ("s", "n") else 1.0
    else:
        depth_scale = 1.0
        ang_dir_scale = 1.0
    z_ovr = (rig.get("z_overrides") or {}).get(d, {})

    bones_by_id = {b["id"]: b for b in rig.get("bones", [])}
    order: list[str] = []
    remaining = [b["id"] for b in rig.get("bones", [])]
    visited: set[str] = set()
    while remaining:
        progressed = False
        nxt: list[str] = []
        for bid in remaining:
            par = bones_by_id[bid].get("parent")
            if par is None or par in visited:
                order.append(bid)
                visited.add(bid)
                progressed = True
            else:
                nxt.append(bid)
        if not progressed:
            order.extend(nxt)
            break
        remaining = nxt

    def _rest_xy(bone_id: str) -> tuple[float, float]:
        bdef_i = bones_by_id[bone_id]
        bx_i = float(bdef_i["x"])
        by_i = float(bdef_i["y"])
        if isinstance(bone_overrides, dict) and bone_id in bone_overrides:
            ov = bone_overrides[bone_id]
            if isinstance(ov, (list, tuple)) and len(ov) >= 2:
                try:
                    ox, oy = float(ov[0]), float(ov[1])
                    if math.isfinite(ox) and math.isfinite(oy):
                        bx_i = max(0.01, min(0.99, ox))
                        by_i = max(0.01, min(0.99, oy))
                except (TypeError, ValueError):
                    pass
        if flip_sign < 0.0:
            bx_i = 1.0 - bx_i
        return (bx_i, by_i)

    world_mats: dict[str, tuple[float, float, float, float, float, float]] = {}
    ik_lower_angles: dict[str, float] = {}
    out: dict[str, dict[str, Any]] = {}
    for bid in order:
        bdef = bones_by_id[bid]
        bx, by = _rest_xy(bid)
        loc = local_pose.get(bid, {})
        dx = float(loc.get("dx", 0.0)) * flip_sign * depth_scale
        dy = float(loc.get("dy", 0.0))
        ang = float(loc.get("angle", 0.0)) * flip_sign * ang_dir_scale
        sx = float(loc.get("sx", 1.0))
        sy = float(loc.get("sy", 1.0))

        par = bdef.get("parent")
        m_par = world_mats.get(par, (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)) if par else (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)

        if bid in upper_to_chain:
            cname, cdef = upper_to_chain[bid]
            lower_bid = str(cdef["lower"])
            if lower_bid in bones_by_id:
                tx_raw, ty_raw = ik_targets[cname]
                tx_t = (1.0 - tx_raw) if flip_sign < 0.0 else tx_raw
                ty_t = min(floor_y, ty_raw) if ("leg" in cname or "shin" in lower_bid) else ty_raw
                hx, hy = _apply_mat(m_par, bx + dx, by + dy)
                lx, ly = _rest_xy(lower_bid)
                seg1_len = max(float(bdef.get("length", 0.14)), math.hypot(lx - bx, ly - by))
                seg2_len = max(0.04, float(bones_by_id[lower_bid].get("length", 0.14)))
                bend_base = float(cdef.get("bend_dir", 1.0)) * flip_sign
                w_ang1, l_ang2 = solve_two_bone_ik(
                    (hx, hy),
                    (tx_t, ty_t),
                    seg1_len,
                    seg2_len,
                    bend_dir=bend_base,
                )
                par_world_ang = math.degrees(math.atan2(m_par[3], m_par[0]))
                ang = w_ang1 - par_world_ang
                ik_lower_angles[lower_bid] = l_ang2
        elif bid in ik_lower_angles:
            ang = ik_lower_angles[bid]
            dx = 0.0
            dy = 0.0

        m_loc = _local_bone_matrix(bx, by, dx, dy, ang, sx, sy)
        m_world = _mat_mul(m_par, m_loc)
        world_mats[bid] = m_world

        wx, wy = _apply_mat(m_world, bx, by)
        blen = float(bdef.get("length", 0.14))
        ex, ey = _apply_mat(m_world, bx, by + blen)
        is_leg_bone = ("leg" in bid or "thigh" in bid or "shin" in bid)
        if is_leg_bone and wy > floor_y:
            wy = floor_y
        if is_leg_bone and ey > floor_y:
            ey = floor_y
        world_ang = math.degrees(math.atan2(m_world[3], m_world[0]))
        out[bid] = {
            "bone_id": bid,
            "parent": par,
            "rest_x": round(bx, 4),
            "rest_y": round(by, 4),
            "world_x": round(wx, 4),
            "world_y": round(wy, 4),
            "end_x": round(ex, 4),
            "end_y": round(ey, 4),
            "dx": round(wx - bx, 4),
            "dy": round(wy - by, 4),
            "local_dx": round(dx, 4),
            "local_dy": round(dy, 4),
            "local_angle_deg": round(ang, 3),
            "world_angle_deg": round(world_ang, 3),
            "sx": round(sx, 4),
            "sy": round(sy, 4),
            "z": int(z_ovr.get(bid, bdef.get("z", 40))),
            "matrix": [round(v, 6) for v in m_world],
        }
    return out


# --- Rig Repository CRUD ---


def list_rigs(rigs_root: Path) -> list[dict[str, Any]]:
    rigs: list[dict[str, Any]] = [copy.deepcopy(v) for v in BUILTIN_RIGS.values()]
    if rigs_root.is_dir():
        for rdir in sorted(rigs_root.iterdir()):
            if not rdir.is_dir():
                continue
            rfile = rdir / "rig.json"
            if not rfile.is_file():
                continue
            try:
                raw = json.loads(rfile.read_text(encoding="utf-8"))
                norm = validate_rig_definition(raw)
                norm["is_builtin"] = False
                norm["created_at"] = raw.get("created_at")
                norm["updated_at"] = raw.get("updated_at")
                rigs.append(norm)
            except Exception:
                continue
    return rigs


def get_rig(rigs_root: Path, rig_id: str) -> dict[str, Any] | None:
    rid = validate_safe_id(rig_id, "rig_id")
    if rid in BUILTIN_RIGS:
        return copy.deepcopy(BUILTIN_RIGS[rid])
    rdir = safe_rig_dir(rigs_root, rid)
    rfile = rdir / "rig.json"
    if not rfile.is_file():
        return None
    raw = json.loads(rfile.read_text(encoding="utf-8"))
    norm = validate_rig_definition(raw)
    norm["is_builtin"] = False
    norm["created_at"] = raw.get("created_at")
    norm["updated_at"] = raw.get("updated_at")
    return norm


def create_custom_rig(
    rigs_root: Path,
    *,
    name: str,
    rig_id: str | None = None,
    archetype: str = "humanoid",
    base_rig_id: str = "humanoid_standard",
    bones: list[dict[str, Any]] | None = None,
    clips: dict[str, Any] | None = None,
    description: str = "",
) -> dict[str, Any]:
    clean_name = str(name or "").strip()
    if not clean_name:
        raise ValueError("Rig name is required")
    rigs_root.mkdir(parents=True, exist_ok=True)
    if rig_id is not None and str(rig_id).strip():
        rid = validate_safe_id(rig_id, "rig_id")
        if rid in BUILTIN_RIGS:
            raise ValueError(f"Cannot overwrite built-in rig `{rid}`")
        rdir = safe_rig_dir(rigs_root, rid)
        if (rdir / "rig.json").exists():
            raise FileExistsError(f"Custom rig already exists: {rid}")
    else:
        base_slug = sanitize_slug(clean_name)
        rid = base_slug
        idx = 2
        while rid in BUILTIN_RIGS or (safe_rig_dir(rigs_root, rid) / "rig.json").exists():
            rid = f"{base_slug}_{idx}"
            idx += 1
        rdir = safe_rig_dir(rigs_root, rid)

    template = BUILTIN_RIGS.get(str(base_rig_id or "humanoid_standard").strip(), BUILTIN_RIGS["humanoid_standard"])
    merged_clips = copy.deepcopy(template["clips"])
    if isinstance(clips, dict):
        merged_clips.update(clips)

    now = _now_iso()
    rig_payload = validate_rig_definition({
        "id": rid,
        "name": clean_name,
        "archetype": archetype or template["archetype"],
        "description": description or template["description"],
        "is_builtin": False,
        "bones": copy.deepcopy(bones if bones is not None else template["bones"]),
        "z_overrides": copy.deepcopy(template.get("z_overrides") or {}),
        "clips": merged_clips,
    })
    rig_payload["is_builtin"] = False
    rig_payload["created_at"] = now
    rig_payload["updated_at"] = now
    _write_json_atomic(rdir / "rig.json", rig_payload)
    return rig_payload


def delete_custom_rig(rigs_root: Path, rig_id: str) -> dict[str, Any]:
    rid = validate_safe_id(rig_id, "rig_id")
    if rid in BUILTIN_RIGS:
        raise ValueError(f"Built-in rig `{rid}` cannot be deleted")
    rdir = safe_rig_dir(rigs_root, rid)
    if not (rdir / "rig.json").is_file():
        raise FileNotFoundError(f"Unknown custom rig: {rid}")
    shutil.rmtree(rdir)
    return {"ok": True, "deleted": True, "rig_id": rid}
