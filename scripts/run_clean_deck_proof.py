#!/usr/bin/env python3
"""2-sprite visual proof of clean socket-free top-down vehicle hulls (weapons attach via code hardpoints)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
STUDIO_CLI = ROOT / "scripts" / "studio.py"
SAMPLES_DIR = ROOT / "samples"
PROFILE = ROOT / "profiles" / "topdown_scifi_rts.json"

REF_BW_SHIP = Path(os.environ.get("STUDIO_BENCH_REF_BW_SHIP", SAMPLES_DIR / "refs" / "breakwater_cruiser.png"))
REF_AU_SHIP = Path(os.environ.get("STUDIO_BENCH_REF_AU_SHIP", SAMPLES_DIR / "refs" / "aurelian_cruiser.png"))


def composite_tile(path: Path, size: int = 340, checker: bool = False) -> Image.Image:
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
    # 1. Clean-deck Aurelian Hover-Tank (no circular turret hole)
    prompt_au = (
        "Heavy antigrav hover-tank hull using ONLY the ornate ivory-white ceramic armor plating, "
        "carved gilded gold filigree trim, layered cathedral armor plates, and rear golden thrusters from image 1, "
        "built as a compact wide hover-tank chassis with swept side repulsor pods. "
        "Continuous sculpted armored central roof carapace with zero circular rings, zero turret holes, and zero gun barrels."
    )
    subprocess.run([
        sys.executable, str(STUDIO_CLI), "generate",
        "--profile", str(PROFILE),
        "--mode", "style",
        "--quant", "q6",
        "--steps", "8",
        "--ref1", str(REF_AU_SHIP),
        "--prompt", prompt_au,
        "--seed", "404",
        "--cutout", "birefnet",
        "--export-size", "256",
        "--out", str(SAMPLES_DIR),
        "--name", "clean_au_hovertank",
    ], check=True)

    # 2. Clean-deck Breakwater Armored APC (style mode: no traced Sovereign Dagger ring!)
    prompt_bw = (
        "Heavy tracked armored APC troop carrier hull using ONLY the bolted industrial matte steel-grey armor slabs, "
        "chamfered rectangular nose prow, hazard-stripe shoulder sponsons, dark armored top treads, and rear warm amber-orange thrusters from image 1. "
        "Continuous flat sealed armored roof hull with rectangular troop access hatch plates along the dorsal spine and zero circular turret sockets, zero dark holes, and zero mounted weapons."
    )
    subprocess.run([
        sys.executable, str(STUDIO_CLI), "generate",
        "--profile", str(PROFILE),
        "--mode", "style",
        "--quant", "q6",
        "--steps", "8",
        "--ref1", str(REF_BW_SHIP),
        "--prompt", prompt_bw,
        "--seed", "404",
        "--cutout", "birefnet",
        "--export-size", "256",
        "--out", str(SAMPLES_DIR),
        "--name", "clean_bw_apc",
    ], check=True)

    au_meta = json.loads((SAMPLES_DIR / "clean_au_hovertank_style_q6_meta.json").read_text(encoding="utf-8"))["runs"][0]
    bw_meta = json.loads((SAMPLES_DIR / "clean_bw_apc_style_q6_meta.json").read_text(encoding="utf-8"))["runs"][0]

    rows_spec = [
        ("Clean Deck Proof (Zero Weapon Sockets / Rings - Weapons Attach via Hardpoints)", [
            (f"Aurelian Hover-Tank Raw ({au_meta['gen_s']}s)", Path(au_meta["raw_png"]), False),
            ("Aurelian BiRefNet 256px RGBA", Path(au_meta["cutout_png"]), True),
            (f"Breakwater APC Raw ({bw_meta['gen_s']}s)", Path(bw_meta["raw_png"]), False),
            ("Breakwater BiRefNet 256px RGBA", Path(bw_meta["cutout_png"]), True),
        ])
    ]

    tile = 340
    pad = 14
    label_h = 32
    row_hdr = 28
    cols = 4
    board = Image.new("RGB", (cols * tile + (cols + 1) * pad, row_hdr + tile + label_h + 2 * pad), (8, 10, 14))
    draw = ImageDraw.Draw(board)
    y_cur = pad
    draw.text((pad, y_cur + 4), rows_spec[0][0], fill=(242, 206, 120))
    y_cur += row_hdr
    for idx, (lbl, path, chk) in enumerate(rows_spec[0][1]):
        x = pad + idx * (tile + pad)
        board.paste(composite_tile(path, size=tile, checker=chk), (x, y_cur))
        draw.rectangle([x, y_cur, x + tile - 1, y_cur + tile - 1], outline=(70, 78, 92))
        draw.text((x + 6, y_cur + tile + 6), lbl, fill=(225, 232, 240))

    board_path = SAMPLES_DIR / "clean_deck_no_sockets_board.png"
    board.save(board_path, "PNG")
    print(f"Saved clean-deck board: {board_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
