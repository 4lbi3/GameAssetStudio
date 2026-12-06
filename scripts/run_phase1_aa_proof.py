#!/usr/bin/env python3
"""Phase 1 Before-vs-After + Cross-Genre AA Quality Benchmark for GameAssetStudio."""
from __future__ import annotations

import argparse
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

REF_APC = Path(os.environ.get("STUDIO_BENCH_REF_APC", SAMPLES_DIR / "refs" / "veh_apc_transport_hull.png"))
REF_BW_SHIP = Path(os.environ.get("STUDIO_BENCH_REF_BW_SHIP", SAMPLES_DIR / "refs" / "breakwater_cruiser.png"))
REF_AU_SHIP = Path(os.environ.get("STUDIO_BENCH_REF_AU_SHIP", SAMPLES_DIR / "refs" / "aurelian_cruiser.png"))

OLD_BW_APC = SAMPLES_DIR / "bw_apc_qwen2511_fast_s101.png"
OLD_AU_TANK = SAMPLES_DIR / "au_tank_qwen2511_fast_s202.png"


def run_studio(case_name: str, cli_args: list[str]) -> dict:
    print(f"\n=== Phase 1 Proof: {case_name} ===")
    t0 = time.perf_counter()
    subprocess.run([sys.executable, str(STUDIO_CLI), "generate", *cli_args], check=True)
    elapsed = time.perf_counter() - t0
    print(f"Finished {case_name} in {elapsed:.2f}s")
    return {"case": case_name, "wall_s": round(elapsed, 2)}


def composite_tile(path: Path, size: int = 360, checker: bool = False) -> Image.Image:
    canvas = Image.new("RGB", (size, size), (14, 16, 22))
    if checker:
        draw = ImageDraw.Draw(canvas)
        step = 20
        for y in range(0, size, step):
            for x in range(0, size, step):
                col = (34, 38, 46) if ((x // step + y // step) % 2 == 0) else (22, 25, 31)
                draw.rectangle([x, y, x + step - 1, y + step - 1], fill=col)
    with Image.open(path) as im:
        rgba = im.convert("RGBA")
        rgba.thumbnail((size - 18, size - 18), Image.Resampling.LANCZOS)
        ox = (size - rgba.width) // 2
        oy = (size - rgba.height) // 2
        bg_a = canvas.convert("RGBA")
        bg_a.alpha_composite(rgba, (ox, oy))
        return bg_a.convert("RGB")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild-case1", action="store_true", help="Only rerun Case 1 and rebuild board using existing Case 2 & 3 outputs")
    args = parser.parse_args()

    # 1. Variant AA Upgrade: Breakwater APC Q6_K + 8-step Lightning + BiRefNet cutout (strict 90-deg overhead lead)
    prompt_bw_variant = (
        "Viewed directly from above (bird's-eye overhead ceiling camera looking straight down at the roof and top deck): "
        "armored Breakwater Bastion APC hull matching the exact overhead footprint, twin top/bottom caterpillar track pairs, and empty black circular roof turret ring from image 1. "
        "Rebuild all top hull armor slabs, beveled forward nose prow, hazard-stripe shoulder sponsons, recessed dark tungsten decking, and rear warm amber-orange fusion thrusters "
        "to match the clean high-contrast cel-shaded metallic finish and crisp comic-inked black outlines of the top-down spaceship in image 2. "
        "Keep the roof turret ring completely empty (NO gun barrel or turret mounted)."
    )
    r1 = run_studio("bw_apc_q6_8step", [
        "--profile", str(ROOT / "profiles" / "topdown_scifi_rts.json"),
        "--mode", "variant",
        "--quant", "q6",
        "--steps", "8",
        "--ref1", str(REF_APC),
        "--ref2", str(REF_BW_SHIP),
        "--prompt", prompt_bw_variant,
        "--negative", "side view, profile view, side elevation, isometric, 3/4 perspective, mounted cannon barrel, blur, text",
        "--seed", "101",
        "--cutout", "birefnet",
        "--export-size", "256",
        "--out", str(SAMPLES_DIR),
        "--name", "p1_bw_apc",
    ])

    wall_runs = [r1]
    if not args.rebuild_case1:
        # 2. Style-Only (Original Silhouette, ZERO tank-track tracing!): Aurelian Cathedral Hover/Grav Tank
        prompt_au_style = (
            "Strict 90-degree flat orthographic top-down 2D tactical sci-fi heavy antigrav hover-tank hull facing right (positive X). "
            "Adopt ONLY the ornate ivory-white ceramic armor plating, carved gilded gold filigree trim, cathedral buttress plates, and warm golden thruster glow style from image 1, "
            "but invent a brand-new streamlined swept hover-chassis battle tank hull with wide side repulsor sponsons and an open circular empty turret mounting socket in the center (NO turret mounted, NO gun barrel, NO spaceship bow spire, NO metal caterpillar tracks). "
            "Crisp black ink outlines, clean high-contrast painted 2D game art, isolated on pure solid #000000 black background, zero ground, zero shadows, zero text."
        )
        r2 = run_studio("au_hovertank_style_q6", [
            "--mode", "style",
            "--quant", "q6",
            "--steps", "8",
            "--ref1", str(REF_AU_SHIP),
            "--prompt", prompt_au_style,
            "--negative", "spaceship wings, caterpillar tracks, turret cannon, isometric 3/4 view, blur, text",
            "--seed", "303",
            "--cutout", "birefnet",
            "--export-size", "256",
            "--out", str(SAMPLES_DIR),
            "--name", "p1_au_hovertank",
        ])

        # 3. General-Purpose Non-Sovereign-Reach Proof: Fantasy 2D Action-RPG Knight
        prompt_knight = (
            "Heroic dark-steel armored fantasy knight wielding a glowing rune greatsword with a flowing tattered crimson cloak, "
            "dynamic 3/4 action-RPG idle stance facing right, full body visible from horned helm down to armored greaves and boots, "
            "rich hand-painted AA indie game character illustration style."
        )
        r3 = run_studio("rpg_knight_concept_q6", [
            "--profile", str(ROOT / "profiles" / "generic_2d_rpg.json"),
            "--mode", "concept",
            "--quant", "q6",
            "--steps", "8",
            "--prompt", prompt_knight,
            "--seed", "505",
            "--cutout", "birefnet",
            "--export-size", "512",
            "--out", str(SAMPLES_DIR),
            "--name", "p1_rpg_knight",
        ])
        wall_runs.extend([r2, r3])
    else:
        old_res = json.loads((SAMPLES_DIR / "phase1_aa_results.json").read_text(encoding="utf-8"))
        wall_runs.extend(old_res["wall_runs"][1:])

    bw_meta = json.loads((SAMPLES_DIR / "p1_bw_apc_variant_q6_meta.json").read_text(encoding="utf-8"))["runs"][0]
    au_meta = json.loads((SAMPLES_DIR / "p1_au_hovertank_style_q6_meta.json").read_text(encoding="utf-8"))["runs"][0]
    kn_meta = json.loads((SAMPLES_DIR / "p1_rpg_knight_concept_q6_meta.json").read_text(encoding="utf-8"))["runs"][0]

    summary = {
        "bw_variant_q6": bw_meta,
        "au_style_q6": au_meta,
        "rpg_concept_q6": kn_meta,
        "wall_runs": wall_runs,
    }
    (SAMPLES_DIR / "phase1_aa_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    rows_spec = [
        ("Row 1: Variant Quality Jump (Q4 4-step vs Q6 8-step + MIT BiRefNet)", [
            ("Before: Q4_K_M 4-step", OLD_BW_APC, False),
            (f"After: Q6_K 8-step ({bw_meta['gen_s']}s)", Path(bw_meta["raw_png"]), False),
            ("BiRefNet 256px RGBA", Path(bw_meta["cutout_png"]), True),
        ]),
        ("Row 2: Original Hover-Tank Silhouette (No Track Tracing --mode style)", [
            ("Style Ref Only (Shipset-03)", REF_AU_SHIP, False),
            ("Before: Traced Track Tank", OLD_AU_TANK, False),
            (f"After: Original Hover Hull ({au_meta['gen_s']}s)", Path(au_meta["raw_png"]), False),
            ("BiRefNet 256px RGBA", Path(au_meta["cutout_png"]), True),
        ]),
        ("Row 3: Game-Agnostic AA Concept (--mode concept Qwen-2512 + BiRefNet)", [
            (f"RPG Knight Raw 1024px ({kn_meta['gen_s']}s)", Path(kn_meta["raw_png"]), False),
            (f"BiRefNet 512px RGBA ({kn_meta['cutout_s']}s)", Path(kn_meta["cutout_png"]), True),
        ]),
    ]

    tile = 340
    pad = 14
    label_h = 32
    row_hdr = 28
    max_cols = max(len(items) for _, items in rows_spec)
    board_w = max_cols * tile + (max_cols + 1) * pad
    board_h = len(rows_spec) * (row_hdr + tile + label_h + pad) + pad
    board = Image.new("RGB", (board_w, board_h), (8, 10, 14))
    draw = ImageDraw.Draw(board)

    y_cur = pad
    for title, items in rows_spec:
        draw.text((pad, y_cur + 4), title, fill=(242, 206, 120))
        y_cur += row_hdr
        for c_idx, (lbl, path, is_chk) in enumerate(items):
            x = pad + c_idx * (tile + pad)
            cell = composite_tile(path, size=tile, checker=is_chk)
            board.paste(cell, (x, y_cur))
            draw.rectangle([x, y_cur, x + tile - 1, y_cur + tile - 1], outline=(70, 78, 92))
            draw.text((x + 6, y_cur + tile + 6), lbl, fill=(225, 232, 240))
        y_cur += tile + label_h + pad

    board_path = SAMPLES_DIR / "phase1_aa_upgrade_board.png"
    board.save(board_path, "PNG")
    print(f"\nSaved Phase 1 AA Upgrade Board: {board_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
