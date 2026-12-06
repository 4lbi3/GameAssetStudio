#!/usr/bin/env python3
"""Honest PBR AA quality proof (un-distilled Qwen-Image-2512 Q6_K, 24 steps, CFG 3.5, no Lightning)
comparing directly against the user's real shipset-02/03 tank sprites + a playable 2D side-view game sprite.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
STUDIO_CLI = ROOT / "scripts" / "studio.py"
SAMPLES_DIR = ROOT / "samples"
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

USER_REAL_BW_TANK = Path(os.environ.get("STUDIO_BENCH_BW_TANK", SAMPLES_DIR / "refs" / "bw_battle_tank_hull.png"))
USER_REAL_AU_TANK = Path(os.environ.get("STUDIO_BENCH_AU_TANK", SAMPLES_DIR / "refs" / "au_battle_tank_hull.png"))


def run_case(name: str, cli_args: list[str]) -> float:
    print(f"\n=== PBR AA Proof: {name} ===")
    t0 = time.perf_counter()
    subprocess.run([sys.executable, str(STUDIO_CLI), "generate", *cli_args], check=True)
    dt = time.perf_counter() - t0
    print(f"Finished {name} in {dt:.2f}s")
    return round(dt, 2)


def composite_tile(path: Path, size: int = 340, checker: bool = False, native_strip: bool = False) -> Image.Image:
    canvas = Image.new("RGB", (size, size), (14, 16, 22))
    if checker or native_strip:
        draw = ImageDraw.Draw(canvas)
        step = 20
        for y in range(0, size, step):
            for x in range(0, size, step):
                col = (34, 38, 46) if ((x // step + y // step) % 2 == 0) else (22, 25, 31)
                draw.rectangle([x, y, x + step - 1, y + step - 1], fill=col)

    with Image.open(path) as im:
        rgba = im.convert("RGBA")
        if native_strip:
            # Show true 128px playable game sprite 1:1 on an example platform/ground bar
            draw = ImageDraw.Draw(canvas)
            ground_y = int(size * 0.72)
            draw.rectangle([0, ground_y, size - 1, size - 1], fill=(38, 43, 52))
            draw.line([(0, ground_y), (size - 1, ground_y)], fill=(78, 88, 104), width=2)
            s128 = rgba.copy()
            s128.thumbnail((128, 128), Image.Resampling.LANCZOS)
            # Align bottom opaque pixel to ground_y
            alpha = s128.getchannel("A")
            bbox = alpha.getbbox()
            bottom_trim = (s128.height - bbox[3]) if bbox else 0
            ox = (size - s128.width) // 2
            oy = ground_y - s128.height + bottom_trim + 2
            bg_a = canvas.convert("RGBA")
            bg_a.alpha_composite(s128, (ox, oy))
            return bg_a.convert("RGB")

        rgba.thumbnail((size - 18, size - 18), Image.Resampling.LANCZOS)
        ox = (size - rgba.width) // 2
        oy = (size - rgba.height) // 2
        bg_a = canvas.convert("RGBA")
        bg_a.alpha_composite(rgba, (ox, oy))
        return bg_a.convert("RGB")


def main() -> int:
    topdown_prof = ROOT / "profiles" / "topdown_scifi_rts.json"
    sideview_prof = ROOT / "profiles" / "sideview_2d_sprite.json"

    # 1. Breakwater PBR Heavy Tracked Tank Hull (2.5D PBR, No Socket, 24 steps CFG 3.5)
    prompt_bw = (
        "Compact wide rectangular armored heavy tank hull chassis facing right, chunky dark steel caterpillar treads "
        "extending top and bottom, heavy matte weathered industrial steel-grey armor blocks bolted with crisp panel seams and fine wear scratches, "
        "angled polygonal armored front prow on the right, yellow-black diagonal hazard stripe corner sponsons, "
        "and warm recessed glowing amber-orange heat radiator grilles across the left rear stern. "
        "Solid continuous multi-layered flat steel upper center deck with hatch seams (zero circular turret ring, zero weapon socket, zero gun barrel)."
    )
    t1 = run_case("pbr_bw_tank", [
        "--profile", str(topdown_prof),
        "--prompt", prompt_bw,
        "--seed", "601",
        "--out", str(SAMPLES_DIR),
        "--name", "pbr_bw_tank",
    ])

    # 2. Aurelian PBR Ornate Ivory & Gold Hover-Tank Hull (2.5D PBR, No Socket, 24 steps CFG 3.5)
    prompt_au = (
        "Compact wide leaf-shaped antigrav heavy hover-tank hull chassis facing right, tapered pointed armored front prow on the right, "
        "weathered matte ivory-cream carved ceramic marble hull plates with subtle fine surface grain and soft bevels, "
        "raised sculpted antique gilded gold-bronze gothic arch ribs and ornate filigree scrollwork framing deep dark shadowed quatrefoil ventilation recesses, "
        "and compact bronze exhaust manifolds on the left rear stern. Solid continuous sculpted ivory-and-gold center dorsal hull carapace "
        "(zero circular turret hole, zero mounting ring, zero gun barrel, zero caterpillar tracks)."
    )
    t2 = run_case("pbr_au_hovertank", [
        "--profile", str(topdown_prof),
        "--prompt", prompt_au,
        "--seed", "602",
        "--out", str(SAMPLES_DIR),
        "--name", "pbr_au_hovertank",
    ])

    # 3. Real Playable 2D Side-View Action Knight Sprite (24 steps CFG 3.5)
    prompt_knight = (
        "Compact playable 2D action-platformer knight character sprite standing in side profile facing right, "
        "clean full-body proportion fitting neatly inside a 1:1 sprite box with sturdy dark brushed-steel plate armor, "
        "visor helmet, short neatly draped crimson cloth tabard (no oversized cape), left-hand kite shield lowered slightly and right hand gripping a clean straight steel broadsword horizontally ready for animation keyframes, "
        "both armored boots planted flat on the baseline."
    )
    t3 = run_case("pbr_playable_2d_knight", [
        "--profile", str(sideview_prof),
        "--prompt", prompt_knight,
        "--seed", "603",
        "--out", str(SAMPLES_DIR),
        "--name", "pbr_2d_knight",
    ])

    m1 = json.loads((SAMPLES_DIR / "pbr_bw_tank_concept_q6_meta.json").read_text(encoding="utf-8"))["runs"][0]
    m2 = json.loads((SAMPLES_DIR / "pbr_au_hovertank_concept_q6_meta.json").read_text(encoding="utf-8"))["runs"][0]
    m3 = json.loads((SAMPLES_DIR / "pbr_2d_knight_concept_q6_meta.json").read_text(encoding="utf-8"))["runs"][0]

    (SAMPLES_DIR / "pbr_proof_results.json").write_text(
        json.dumps({"bw_tank": m1, "au_hovertank": m2, "knight_2d": m3, "wall_s": [t1, t2, t3]}, indent=2),
        encoding="utf-8",
    )

    rows_spec = [
        ("Row 1: Your Real Breakwater Hull vs Local Un-Distilled 2.5D PBR (No Socket, 24-step CFG 3.5)", [
            ("Your Current Sprite (Ref)", USER_REAL_BW_TANK, True, False),
            (f"New Local PBR 1024px ({m1['gen_s']}s)", Path(m1["raw_png"]), False, False),
            ("New BiRefNet 256px RGBA", Path(m1["cutout_png"]), True, False),
        ]),
        ("Row 2: Your Real Aurelian Hull vs Local Un-Distilled 2.5D PBR (No Socket, 24-step CFG 3.5)", [
            ("Your Current Sprite (Ref)", USER_REAL_AU_TANK, True, False),
            (f"New Local PBR 1024px ({m2['gen_s']}s)", Path(m2["raw_png"]), False, False),
            ("New BiRefNet 256px RGBA", Path(m2["cutout_png"]), True, False),
        ]),
        ("Row 3: Playable 2D Side-View Sprite Proof (Not Splash Art)", [
            (f"2D Knight Raw 1024px ({m3['gen_s']}s)", Path(m3["raw_png"]), False, False),
            ("Playable BiRefNet 256px RGBA", Path(m3["cutout_png"]), True, False),
            ("In-Game 128px 1:1 Scale Strip", Path(m3["cutout_png"]), False, True),
        ]),
    ]

    tile = 340
    pad = 14
    label_h = 32
    row_hdr = 28
    board_w = 3 * tile + 4 * pad
    board_h = len(rows_spec) * (row_hdr + tile + label_h + pad) + pad
    board = Image.new("RGB", (board_w, board_h), (8, 10, 14))
    draw = ImageDraw.Draw(board)

    y_cur = pad
    for title, items in rows_spec:
        draw.text((pad, y_cur + 4), title, fill=(242, 206, 120))
        y_cur += row_hdr
        for c_idx, (lbl, path, chk, strip) in enumerate(items):
            x = pad + c_idx * (tile + pad)
            board.paste(composite_tile(path, size=tile, checker=chk, native_strip=strip), (x, y_cur))
            draw.rectangle([x, y_cur, x + tile - 1, y_cur + tile - 1], outline=(70, 78, 92))
            draw.text((x + 6, y_cur + tile + 6), lbl, fill=(225, 232, 240))
        y_cur += tile + label_h + pad

    board_path = SAMPLES_DIR / "pbr_vs_current_board.png"
    board.save(board_path, "PNG")
    print(f"Saved PBR vs Current Board: {board_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
