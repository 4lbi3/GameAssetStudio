#!/usr/bin/env python3
"""Run A/B benchmark on Qwen-Image-Edit-2511 (fast + quality) and FLUX.2-klein-4B."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
GEN_SCRIPT = ROOT / "scripts" / "studio.py"
SAMPLES_DIR = ROOT / "samples"
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

REF_APC = Path(os.environ.get("STUDIO_BENCH_REF_APC", SAMPLES_DIR / "refs" / "veh_apc_transport_hull.png"))
REF_BW_SHIP = Path(os.environ.get("STUDIO_BENCH_REF_BW_SHIP", SAMPLES_DIR / "refs" / "breakwater_cruiser.png"))
REF_TANK = Path(os.environ.get("STUDIO_BENCH_REF_TANK", SAMPLES_DIR / "refs" / "veh_battle_tank_hull.png"))
REF_AU_SHIP = Path(os.environ.get("STUDIO_BENCH_REF_AU_SHIP", SAMPLES_DIR / "refs" / "aurelian_cruiser.png"))

PROMPT_BW_APC = (
    "Strict 90-degree flat orthographic top-down 2D sci-fi armored APC transport hull facing right (positive X). "
    "Preserve the exact top-down orthographic perspective, armored tracks/silhouette proportions, and empty unarmed circular roof turret ring layout from image 1, "
    "but completely rebuild every armor plate, prow, hatch, trim, and thruster vent in the heavy bolted matte industrial steel-grey armor slabs, chamfered prow, "
    "hazard-band shoulders, dark tungsten frame, and warm amber-orange rear glow accents of the spaceship in image 2. "
    "NO turret or gun barrel mounted inside the ring, clean crisp comic-inked black outlines, high-contrast cel-shaded metallic game art, "
    "isolated centered on pure solid #000000 black background, zero ground, zero drop shadows, zero text."
)

PROMPT_AU_TANK = (
    "Strict 90-degree flat orthographic top-down 2D sci-fi heavy grav-hover battle tank hull facing right (positive X). "
    "Preserve the exact 90-degree top-down perspective, armored hull footprint, and empty unarmed central circular turret socket from image 1, "
    "but completely rebuild the chassis in the ornate ivory-white ceramic plating, gilded gold filigree trim, cathedral arch armor plates, "
    "and radiant gold-amber energy vents of the spaceship in image 2. "
    "NO turret or gun mounted in the central socket, clean crisp comic-inked black outlines, high-contrast cel-shaded game sprite art, "
    "isolated centered on pure solid #000000 black background, zero ground, zero drop shadows, zero text."
)

CASES = [
    ("bw_apc", REF_APC, REF_BW_SHIP, PROMPT_BW_APC, "qwen2511", "fast", 101),
    ("bw_apc", REF_APC, REF_BW_SHIP, PROMPT_BW_APC, "qwen2511", "quality", 101),
    ("bw_apc", REF_APC, REF_BW_SHIP, PROMPT_BW_APC, "flux2klein", "fast", 101),
    ("au_tank", REF_TANK, REF_AU_SHIP, PROMPT_AU_TANK, "qwen2511", "fast", 202),
    ("au_tank", REF_TANK, REF_AU_SHIP, PROMPT_AU_TANK, "flux2klein", "fast", 202),
]


def run_with_vram_monitor(cmd: list[str]) -> tuple[float, int]:
    peak_vram = 0
    stop_evt = threading.Event()

    def monitor() -> None:
        nonlocal peak_vram
        while not stop_evt.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=2,
                )
                val = int(out.strip().splitlines()[0])
                if val > peak_vram:
                    peak_vram = val
            except Exception:
                pass
            time.sleep(0.25)

    t = threading.Thread(target=monitor, daemon=True)
    t.start()
    t0 = time.perf_counter()
    try:
        subprocess.run(cmd, check=True)
    finally:
        elapsed = time.perf_counter() - t0
        stop_evt.set()
        t.join(timeout=2)
    return elapsed, peak_vram


def composite_on_dark(path: Path, size: int = 340, checker: bool = False) -> Image.Image:
    canvas = Image.new("RGB", (size, size), (12, 14, 18))
    if checker:
        draw = ImageDraw.Draw(canvas)
        step = 20
        for y in range(0, size, step):
            for x in range(0, size, step):
                col = (26, 30, 36) if ((x // step + y // step) % 2 == 0) else (18, 21, 26)
                draw.rectangle([x, y, x + step - 1, y + step - 1], fill=col)
    with Image.open(path) as im:
        rgba = im.convert("RGBA")
        rgba.thumbnail((size - 20, size - 20), Image.Resampling.LANCZOS)
        ox = (size - rgba.width) // 2
        oy = (size - rgba.height) // 2
        bg_rgba = canvas.convert("RGBA")
        bg_rgba.alpha_composite(rgba, (ox, oy))
        return bg_rgba.convert("RGB")


def main() -> int:
    results = []
    for name, ref1, ref2, prompt, engine, mode, seed in CASES:
        print(f"\n=== Running {name} | {engine} ({mode}) | seed={seed} ===")
        cmd = [
            sys.executable,
            str(GEN_SCRIPT),
            "--engine", engine,
            "--mode", mode,
            "--ref1", str(ref1),
            "--ref2", str(ref2),
            "--prompt", prompt,
            "--seed", str(seed),
            "--count", "1",
            "--out", str(SAMPLES_DIR),
            "--name", name,
            "--compile-preview",
        ]
        elapsed, peak_vram = run_with_vram_monitor(cmd)
        raw_png = SAMPLES_DIR / f"{name}_{engine}_{mode}_s{seed}.png"
        cut_png = SAMPLES_DIR / f"{name}_{engine}_{mode}_s{seed}_cutout256.png"
        results.append({
            "case": name,
            "engine": engine,
            "mode": mode,
            "seed": seed,
            "wall_s": round(elapsed, 2),
            "peak_gpu_mib": peak_vram,
            "raw_png": str(raw_png),
            "cutout_png": str(cut_png),
        })
        print(f"Completed {name} {engine}/{mode} in {elapsed:.2f}s (peak total GPU VRAM: {peak_vram} MiB)")

    (SAMPLES_DIR / "ab_benchmark_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Build ab_comparison_board.png
    tile = 320
    pad = 14
    label_h = 34
    rows_spec = [
        ("Row 1: Breakwater APC Hull (02)", [
            ("Ref1 Template", REF_APC, False),
            ("Ref2 Shipset-02", REF_BW_SHIP, False),
            (f"Qwen2511 Fast ({results[0]['wall_s']}s)", Path(results[0]["raw_png"]), False),
            (f"Qwen2511 Quality ({results[1]['wall_s']}s)", Path(results[1]["raw_png"]), False),
            (f"FLUX.2 Klein ({results[2]['wall_s']}s)", Path(results[2]["raw_png"]), False),
            ("Cutout Preview (Qwen Fast)", Path(results[0]["cutout_png"]), True),
        ]),
        ("Row 2: Aurelian Battle Tank Hull (03)", [
            ("Ref1 Template", REF_TANK, False),
            ("Ref2 Shipset-03", REF_AU_SHIP, False),
            (f"Qwen2511 Fast ({results[3]['wall_s']}s)", Path(results[3]["raw_png"]), False),
            (f"FLUX.2 Klein ({results[4]['wall_s']}s)", Path(results[4]["raw_png"]), False),
            ("Cutout Qwen Fast", Path(results[3]["cutout_png"]), True),
            ("Cutout FLUX.2 Klein", Path(results[4]["cutout_png"]), True),
        ]),
    ]

    cols = max(len(r[1]) for r in rows_spec)
    row_hdr = 28
    board_w = cols * tile + (cols + 1) * pad
    board_h = len(rows_spec) * (row_hdr + tile + label_h + pad) + pad
    board = Image.new("RGB", (board_w, board_h), (8, 10, 14))
    draw = ImageDraw.Draw(board)

    y_cur = pad
    for row_title, items in rows_spec:
        draw.text((pad, y_cur + 4), row_title, fill=(242, 206, 120))
        y_cur += row_hdr
        for c_idx, (lbl, img_path, is_chk) in enumerate(items):
            x = pad + c_idx * (tile + pad)
            cell = composite_on_dark(img_path, size=tile, checker=is_chk)
            board.paste(cell, (x, y_cur))
            draw.rectangle([x, y_cur, x + tile - 1, y_cur + tile - 1], outline=(70, 78, 92))
            draw.text((x + 6, y_cur + tile + 6), lbl, fill=(225, 232, 240))
        y_cur += tile + label_h + pad

    board_path = SAMPLES_DIR / "ab_comparison_board.png"
    board.save(board_path, "PNG")
    print(f"\nSaved comparison board: {board_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
