#!/usr/bin/env python3
"""Live Phase 2 animation proof: Wan 2.2 I2V (25 frames -> 16-frame ping-pong loop) + Host BiRefNet."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STUDIO_CLI = ROOT / "scripts" / "studio.py"
SAMPLES_DIR = ROOT / "samples"
ANIM_OUT = SAMPLES_DIR / "phase2_anim"
ANIM_OUT.mkdir(parents=True, exist_ok=True)

KNIGHT_SPRITE = SAMPLES_DIR / "pbr_2d_knight_concept_q6_s603_rgba_256.png"
TANK_SPRITE = SAMPLES_DIR / "pbr_bw_tank_concept_q6_s601_rgba_256.png"


def cleanup_old_tests() -> None:
    for p in ANIM_OUT.glob("knight_idle_16f_test_*"):
        p.unlink(missing_ok=True)
    diff_p = ANIM_OUT / "knight_motion_diff_6x.png"
    if diff_p.exists():
        diff_p.unlink()


def main() -> int:
    cleanup_old_tests()

    # 1. Playable 2D Side-View Action Knight -> Combat Guard Sword Raise & Cloak Billow (16-frame ping-pong)
    subprocess.run([
        sys.executable, str(STUDIO_CLI), "animate",
        "--start", str(KNIGHT_SPRITE),
        "--anim-mode", "i2v",
        "--loop",
        "--pingpong",
        "--frames", "25",
        "--target-frames", "16",
        "--anchor", "bottom-center",
        "--bg-hex", "#1B1E24",
        "--width", "512",
        "--height", "512",
        "--fps", "12",
        "--cell-size", "256",
        "--cols", "4",
        "--seed", "711",
        "--prompt", (
            "Static locked 2D side-view game camera, zero camera movement, zero zoom. "
            "Clear lively 2D game character animation: the armored knight smoothly raises his steel broadsword higher into an active combat guard "
            "while his chest rises with a deep breath and his crimson cloak billows noticeably backward in a strong gust of wind; "
            "both armored boots stay firmly planted motionless on the flat floor baseline. "
            "Crisp consistent 2D PBR sprite shading, uniform dark slate background."
        ),
        "--keep-raw-frames",
        "--out", str(ANIM_OUT),
        "--name", "knight_ready_16f",
    ], check=True)

    # 2. Top-Down PBR Breakwater Tank -> Reactor Flare & Exhaust Surge (16-frame ping-pong)
    subprocess.run([
        sys.executable, str(STUDIO_CLI), "animate",
        "--start", str(TANK_SPRITE),
        "--anim-mode", "i2v",
        "--loop",
        "--pingpong",
        "--frames", "25",
        "--target-frames", "16",
        "--anchor", "center",
        "--bg-hex", "#000000",
        "--width", "512",
        "--height", "512",
        "--fps", "12",
        "--cell-size", "256",
        "--cols", "4",
        "--seed", "712",
        "--prompt", (
            "Strict locked 90-degree vertical top-down game camera, zero camera rotation, zero zoom. "
            "Clear lively 2D RTS unit animation on pure solid black background: the glowing amber-orange rear radiator grille "
            "flares intensely brighter to white-hot molten orange as bright orange-gold thruster exhaust flames surge outward to the left "
            "from the rear vents while the heavy weathered steel tank hull stays locked in center frame."
        ),
        "--keep-raw-frames",
        "--out", str(ANIM_OUT),
        "--name", "bw_tank_surge_16f",
    ], check=True)

    knight_anim = json.loads((ANIM_OUT / "knight_ready_16f_animation.json").read_text(encoding="utf-8"))
    tank_anim = json.loads((ANIM_OUT / "bw_tank_surge_16f_animation.json").read_text(encoding="utf-8"))
    knight_meta = json.loads((ANIM_OUT / "knight_ready_16f_anim_meta.json").read_text(encoding="utf-8"))
    tank_meta = json.loads((ANIM_OUT / "bw_tank_surge_16f_anim_meta.json").read_text(encoding="utf-8"))
    (ANIM_OUT / "phase2_anim_results.json").write_text(
        json.dumps({
            "knight_ready_16f": {**knight_meta, **knight_anim},
            "bw_tank_surge_16f": {**tank_meta, **tank_anim},
        }, indent=2),
        encoding="utf-8",
    )
    print("Phase 2 lively animation proof completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
