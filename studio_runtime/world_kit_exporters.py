"""Engine-specific exporters for World Kits (`godot4` TileSet/TileMapLayer + collisions + `generic` PNG/JSON)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import struct
import time
from typing import Any
import zipfile

from PIL import Image

try:
    from studio_runtime import engine_integrations, export_formats, world_kit
except ImportError:
    import engine_integrations  # type: ignore[no-redef]
    import export_formats  # type: ignore[no-redef]
    import world_kit  # type: ignore[no-redef]

SUPPORTED_ENGINES = ("godot4", "unity", "ldtk", "tiled", "generic")


def _gd_escape(text: Any) -> str:
    return str(text or "").replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _fmt_num(val: float) -> str:
    return str(int(round(val))) if abs(val - round(val)) < 1e-4 else str(round(val, 2))


def build_godot_tileset_tres(
    res_root: str,
    tile_size: int,
    *,
    perspective: str = "top_down",
    has_blob: bool = False,
    has_iso: bool = False,
    collision_enabled: bool = True,
) -> str:
    persp = str(perspective or "top_down").strip().lower()
    ts = int(tile_size)
    coords_16 = "\n".join(f"{col}:{row}/0 = 0" for row in range(4) for col in range(4))

    ext_lines = [
        f'[ext_resource type="Texture2D" path="{res_root}/textures/tiles/atlas_autotile.png" id="1_atlas"]',
        f'[ext_resource type="Texture2D" path="{res_root}/textures/tiles/tile_secondary.png" id="2_sec"]',
        f'[ext_resource type="Texture2D" path="{res_root}/textures/tiles/tile_primary.png" id="4_prim"]',
    ]
    sec_lines = [
        '[sub_resource type="TileSetAtlasSource" id="TileSetAtlasSource_1"]',
        'texture = ExtResource("2_sec")',
        f"texture_region_size = Vector2i({ts}, {ts})",
        "0:0/0 = 0",
    ]
    sub_blocks: list[str] = [
        "\n".join([
            '[sub_resource type="TileSetAtlasSource" id="TileSetAtlasSource_0"]',
            'texture = ExtResource("1_atlas")',
            f"texture_region_size = Vector2i({ts}, {ts})",
            coords_16,
        ]),
        "\n".join(sec_lines),
    ]
    sources_map = [
        'sources/0 = SubResource("TileSetAtlasSource_0")',
        'sources/1 = SubResource("TileSetAtlasSource_1")',
    ]

    if persp == "isometric" and has_iso:
        iso_h = max(16, ts // 2)
        hw = _fmt_num(ts * 0.5)
        hh = _fmt_num(iso_h * 0.5)
        ext_lines.append(f'[ext_resource type="Texture2D" path="{res_root}/textures/tiles/atlas_iso.png" id="3_iso"]')
        sub_blocks.append("\n".join([
            '[sub_resource type="TileSetAtlasSource" id="TileSetAtlasSource_2"]',
            'texture = ExtResource("3_iso")',
            f"texture_region_size = Vector2i({ts}, {iso_h})",
            coords_16,
        ]))
        solid_lines = [
            '[sub_resource type="TileSetAtlasSource" id="TileSetAtlasSource_3"]',
            'texture = ExtResource("3_iso")',
            f"texture_region_size = Vector2i({ts}, {iso_h})",
            "3:3/0 = 0",
            "3:3/0/modulate = Color(0.55, 0.58, 0.66, 1)",
        ]
        if collision_enabled:
            solid_lines.append(f"3:3/0/physics_layer_0/polygon_0/points = PackedVector2Array(0, -{hh}, {hw}, 0, 0, {hh}, -{hw}, 0)")
        sub_blocks.append("\n".join(solid_lines))
        sources_map.extend([
            'sources/2 = SubResource("TileSetAtlasSource_2")',
            'sources/3 = SubResource("TileSetAtlasSource_3")',
        ])
        res_lines = [
            "tile_shape = 1",
            "tile_layout = 5",
            f"tile_size = Vector2i({ts}, {iso_h})",
        ]
        prim_src_idx = 4
    else:
        hw = _fmt_num(ts * 0.5)
        hh = _fmt_num(ts * 0.5)
        if has_blob:
            ext_lines.append(f'[ext_resource type="Texture2D" path="{res_root}/textures/tiles/atlas_blob.png" id="3_blob"]')
            blob_lines = [
                '[sub_resource type="TileSetAtlasSource" id="TileSetAtlasSource_2"]',
                'texture = ExtResource("3_blob")',
                f"texture_region_size = Vector2i({ts}, {ts})",
            ]
            _peering_bits = (
                (world_kit.BLOB_N, "top_side"),
                (world_kit.BLOB_NE, "top_right_corner"),
                (world_kit.BLOB_E, "right_side"),
                (world_kit.BLOB_SE, "bottom_right_corner"),
                (world_kit.BLOB_S, "bottom_side"),
                (world_kit.BLOB_SW, "bottom_left_corner"),
                (world_kit.BLOB_W, "left_side"),
                (world_kit.BLOB_NW, "top_left_corner"),
            )
            seen_cells: set[tuple[int, int]] = set()
            for mask, (col, row) in world_kit.BLOB_47_COORDS.items():
                seen_cells.add((col, row))
                blob_lines.append(f"{col}:{row}/0 = 0")
                blob_lines.append(f"{col}:{row}/0/terrain_set = 0")
                blob_lines.append(f"{col}:{row}/0/terrain = 0")
                for bflag, bname in _peering_bits:
                    if mask & bflag:
                        blob_lines.append(f"{col}:{row}/0/terrains_peering_bit/{bname} = 0")
                if persp == "side_scroller" and collision_enabled:
                    blob_lines.append(
                        f"{col}:{row}/0/physics_layer_0/polygon_0/points = PackedVector2Array(-{hw}, -{hh}, {hw}, -{hh}, {hw}, {hh}, -{hw}, {hh})"
                    )
            if (7, 5) not in seen_cells:
                blob_lines.append("7:5/0 = 0")
            sub_blocks.append("\n".join(blob_lines))
            sources_map.append('sources/2 = SubResource("TileSetAtlasSource_2")')

        solid_id = "sources/3" if has_blob else "sources/2"
        solid_sub = "TileSetAtlasSource_3" if has_blob else "TileSetAtlasSource_2"
        solid_lines = [
            f'[sub_resource type="TileSetAtlasSource" id="{solid_sub}"]',
            'texture = ExtResource("1_atlas")',
            f"texture_region_size = Vector2i({ts}, {ts})",
            "3:3/0 = 0",
            "3:3/0/modulate = Color(0.54, 0.56, 0.62, 1)",
        ]
        if collision_enabled:
            solid_lines.append(
                f"3:3/0/physics_layer_0/polygon_0/points = PackedVector2Array(-{hw}, -{hh}, {hw}, -{hh}, {hw}, {hh}, -{hw}, {hh})"
            )
        sub_blocks.append("\n".join(solid_lines))
        sources_map.append(f'{solid_id} = SubResource("{solid_sub}")')
        res_lines = [f"tile_size = Vector2i({ts}, {ts})"]
        if has_blob:
            res_lines.extend([
                "terrain_set_0/mode = 0",
                'terrain_set_0/terrain_0/name = "PrimaryGround"',
                "terrain_set_0/terrain_0/color = Color(0.2, 0.83, 0.6, 1)",
            ])
        prim_src_idx = 4 if has_blob else 3

    sub_blocks.append("\n".join([
        f'[sub_resource type="TileSetAtlasSource" id="TileSetAtlasSource_{prim_src_idx}"]',
        'texture = ExtResource("4_prim")',
        f"texture_region_size = Vector2i({ts}, {ts})",
        "0:0/0 = 0",
    ]))
    sources_map.append(f'sources/{prim_src_idx} = SubResource("TileSetAtlasSource_{prim_src_idx}")')

    if collision_enabled:
        res_lines.extend([
            "physics_layer_0/collision_layer = 1",
            "physics_layer_0/collision_mask = 1",
        ])
    res_lines.extend(sources_map)

    load_steps = len(ext_lines) + len(sub_blocks) + 1
    return (
        f'[gd_resource type="TileSet" load_steps={load_steps} format=3]\n\n'
        + "\n".join(ext_lines)
        + "\n\n"
        + "\n\n".join(sub_blocks)
        + "\n\n[resource]\n"
        + "\n".join(res_lines)
        + "\n"
    )


def build_blob_map_gd_dict() -> str:
    items = [f"\t{mask}: Vector2i({col}, {row})," for mask, (col, row) in world_kit.BLOB_47_COORDS.items()]
    return "const BLOB_MAP: Dictionary = {\n" + "\n".join(items) + "\n}"


def pack_godot_tile_map_data(cells: list[tuple[int, int, int, int, int, int]]) -> str:
    """Serialize TileMapLayer cells [(x, y, source_id, atlas_x, atlas_y, alt)] into Godot 4.3 PackedByteArray."""
    buf = bytearray(struct.pack("<H", 0))
    for x, y, src_id, ax, ay, alt in cells:
        buf.extend(struct.pack("<hhHHHH", int(x), int(y), int(src_id), int(ax), int(ay), int(alt)))
    return "PackedByteArray(" + ", ".join(str(b) for b in buf) + ")"


def compute_godot_tile_map_cells(
    grid: list[list[int]],
    perspective: str,
    *,
    has_blob: bool = False,
    has_iso: bool = False,
    include_walls_in_mask: bool = False,
) -> list[tuple[int, int, int, int, int, int]]:
    """Compute Godot 4 TileSet Atlas coordinates for every tile in `grid`."""
    h = len(grid)
    w = len(grid[0]) if h else 0
    persp = str(perspective or "top_down").strip().lower()
    blob_src_id = 2 if has_blob else 0
    solid_src_id = 3 if (has_blob or (persp == "isometric" and has_iso)) else 2

    def _is_p(cx: int, cy: int) -> bool:
        if cx < 0 or cx >= w or cy < 0 or cy >= h:
            return False
        v = int(grid[cy][cx])
        return v >= 1 if include_walls_in_mask else (v == 1)

    cells: list[tuple[int, int, int, int, int, int]] = []
    for y in range(h):
        for x in range(w):
            v = int(grid[y][x])
            if v == 2:
                cells.append((x, y, solid_src_id, 3, 3, 0))
            elif v == 1:
                if persp == "isometric":
                    cm = 0
                    if _is_p(x, y - 1):
                        cm |= 1
                    if _is_p(x + 1, y):
                        cm |= 2
                    if _is_p(x, y + 1):
                        cm |= 4
                    if _is_p(x - 1, y):
                        cm |= 8
                    src = 2 if has_iso else 0
                    ax, ay = (cm % 4, cm // 4) if has_iso else (0, 0)
                    cells.append((x, y, src, ax, ay, 0))
                else:
                    n, e, s, w_f = _is_p(x, y - 1), _is_p(x + 1, y), _is_p(x, y + 1), _is_p(x - 1, y)
                    mask = 0
                    if n:
                        mask |= 1
                    if n and e and _is_p(x + 1, y - 1):
                        mask |= 2
                    if e:
                        mask |= 4
                    if s and e and _is_p(x + 1, y + 1):
                        mask |= 8
                    if s:
                        mask |= 16
                    if s and w_f and _is_p(x - 1, y + 1):
                        mask |= 32
                    if w_f:
                        mask |= 64
                    if n and w_f and _is_p(x - 1, y - 1):
                        mask |= 128
                    col, row = world_kit.BLOB_47_COORDS.get(world_kit.canonical_blob_mask(mask), (0, 0))
                    cells.append((x, y, blob_src_id, col, row, 0))
            elif persp != "side_scroller":
                sec_src = (2 if has_iso else 1) if persp == "isometric" else 1
                cells.append((x, y, sec_src, 0, 0, 0))
    return cells


def _default_world_demo_grid(persp: str, map_w: int = 14, map_h: int = 9) -> list[list[int]]:
    grid: list[list[int]] = []
    for y in range(map_h):
        row: list[int] = []
        for x in range(map_w):
            if persp == "side_scroller":
                floor_tile = (y >= map_h - 2) and x not in (6, 7)
                mid_ledge = (y == 5) and (4 <= x <= 8)
                top_ledge = (y == 3) and (9 <= x <= 12)
                row.append(1 if (floor_tile or mid_ledge or top_ledge) else 0)
            else:
                border_wall = (x == 1 or x == map_w - 2 or y == 1 or y == map_h - 2) and not (
                    x == map_w // 2 and y == map_h - 2
                )
                pillar = (x == 5 and y == 4) or (x == 9 and y == 5)
                inner_court = (2 <= x <= map_w - 3) and (2 <= y <= map_h - 3)
                if border_wall or pillar:
                    row.append(2)
                elif inner_court and not (x == 3 and y == 3):
                    row.append(1)
                else:
                    row.append(0)
        grid.append(row)
    return grid


def _export_godot4_world_files(
    pack_dir: Path,
    res_root: str,
    kit: dict[str, Any],
    comps: list[dict[str, Any]],
    exported_rel_map: dict[str, str],
    *,
    has_blob: bool,
    has_iso: bool,
) -> list[str]:
    ts = int(kit["tile_size"])
    persp = str(kit.get("perspective") or "top_down").strip().lower()
    is_px = bool(kit.get("pixel_crisp", False))
    collision_enabled = bool(kit.get("collision_enabled", True))
    pixel_filter_line = "texture_filter = 1\n" if is_px else ""

    tileset_dir = pack_dir / "tileset"
    scenes_dir = pack_dir / "scenes"
    tileset_dir.mkdir(parents=True, exist_ok=True)
    scenes_dir.mkdir(parents=True, exist_ok=True)

    (tileset_dir / "world_tileset.tres").write_text(
        build_godot_tileset_tres(
            res_root,
            ts,
            perspective=persp,
            has_blob=has_blob,
            has_iso=has_iso,
            collision_enabled=collision_enabled,
        ),
        encoding="utf-8",
    )

    prop_comps = [c for c in comps if c["kind"] == "prop" and c["id"] in exported_rel_map]
    has_backdrop = "backdrop_parallax" in exported_rel_map

    prop_loads = ",\n".join(
        f'\t"{_gd_escape(p["id"])}": "{res_root}/{exported_rel_map[p["id"]]}"'
        for p in prop_comps
    )
    prop_pivots = ",\n".join(
        f'\t"{_gd_escape(p["id"])}": Vector2({round(0.5 - float(p["pivot_x"]), 4)}, {round(0.5 - float(p["pivot_y"]), 4)})'
        for p in prop_comps
        if p.get("pivot_x") is not None and p.get("pivot_y") is not None
    )

    map_w = 14
    map_h = 9
    blob_src_id = 2 if has_blob else 0
    solid_src_id = 3 if (has_blob or (persp == "isometric" and has_iso)) else 2
    col_r = round(ts * 0.28, 1)

    (scenes_dir / "world_demo.gd").write_text(
        "\n".join([
            "extends Node2D",
            "",
            f"const TILE_SIZE: int = {ts}",
            f'const PERSPECTIVE: String = "{_gd_escape(persp)}"',
            f"const MAP_W: int = {map_w}",
            f"const MAP_H: int = {map_h}",
            f"const BLOB_SOURCE_ID: int = {blob_src_id}",
            f"const SOLID_SOURCE_ID: int = {solid_src_id}",
            f"const COLLISION_ENABLED: bool = {'true' if collision_enabled else 'false'}",
            "const PROP_PATHS: Dictionary = {",
            prop_loads,
            "}",
            "const PROP_PIVOTS: Dictionary = {",
            prop_pivots,
            "}",
            build_blob_map_gd_dict(),
            "",
            "@onready var ground_layer: TileMapLayer = $GroundTiles",
            "@onready var props_root: Node2D = $PropsLayer",
            "@onready var info_label: Label = $HUD/InfoLabel",
            "",
            "var _grid: Array = []",
            "",
            "func _ready() -> void:",
            "\tprops_root.y_sort_enabled = true",
            "\tfor y in range(MAP_H):",
            "\t\tvar row: Array = []",
            "\t\tfor x in range(MAP_W):",
            '\t\t\tif PERSPECTIVE == "side_scroller":',
            "\t\t\t\tvar floor_tile: bool = (y >= MAP_H - 2 and x != 6 and x != 7)",
            "\t\t\t\tvar mid_ledge: bool = (y == 5 and x >= 4 and x <= 8)",
            "\t\t\t\tvar top_ledge: bool = (y == 3 and x >= 9 and x <= 12)",
            "\t\t\t\trow.append(1 if (floor_tile or mid_ledge or top_ledge) else 0)",
            "\t\t\telse:",
            "\t\t\t\tvar border_wall: bool = (x == 1 or x == MAP_W - 2 or y == 1 or y == MAP_H - 2) and not (x == MAP_W / 2 and y == MAP_H - 2)",
            "\t\t\t\tvar pillar: bool = ((x == 5 and y == 4) or (x == 9 and y == 5))",
            "\t\t\t\tvar inner_court: bool = (x >= 2 and x <= MAP_W - 3 and y >= 2 and y <= MAP_H - 3)",
            "\t\t\t\tif border_wall or pillar:",
            "\t\t\t\t\trow.append(2)",
            "\t\t\t\telif inner_court and not (x == 3 and y == 3):",
            "\t\t\t\t\trow.append(1)",
            "\t\t\t\telse:",
            "\t\t\t\t\trow.append(0)",
            "\t\t_grid.append(row)",
            "\t_paint_autotiles()",
            "\t_place_props()",
            "",
            "func _is_prim(x: int, y: int) -> bool:",
            "\tif x < 0 or x >= MAP_W or y < 0 or y >= MAP_H:",
            "\t\treturn false",
            "\treturn int(_grid[y][x]) >= 1",
            "",
            "func _blob_mask_at(x: int, y: int) -> int:",
            "\tvar n: bool = _is_prim(x, y - 1)",
            "\tvar e: bool = _is_prim(x + 1, y)",
            "\tvar s: bool = _is_prim(x, y + 1)",
            "\tvar w: bool = _is_prim(x - 1, y)",
            "\tvar mask: int = 0",
            "\tif n: mask |= 1",
            "\tif n and e and _is_prim(x + 1, y - 1): mask |= 2",
            "\tif e: mask |= 4",
            "\tif s and e and _is_prim(x + 1, y + 1): mask |= 8",
            "\tif s: mask |= 16",
            "\tif s and w and _is_prim(x - 1, y + 1): mask |= 32",
            "\tif w: mask |= 64",
            "\tif n and w and _is_prim(x - 1, y - 1): mask |= 128",
            "\treturn mask",
            "",
            "func _cardinal_mask_at(x: int, y: int) -> int:",
            "\tvar mask: int = 0",
            "\tif _is_prim(x, y - 1): mask |= 1",
            "\tif _is_prim(x + 1, y): mask |= 2",
            "\tif _is_prim(x, y + 1): mask |= 4",
            "\tif _is_prim(x - 1, y): mask |= 8",
            "\treturn mask",
            "",
            "func _paint_autotiles() -> void:",
            "\tfor y in range(MAP_H):",
            "\t\tfor x in range(MAP_W):",
            "\t\t\tvar cell_val: int = int(_grid[y][x])",
            "\t\t\tif cell_val == 2:",
            "\t\t\t\tground_layer.set_cell(Vector2i(x, y), SOLID_SOURCE_ID, Vector2i(3, 3))",
            "\t\t\telif cell_val == 1:",
            '\t\t\t\tif PERSPECTIVE == "isometric":',
            "\t\t\t\t\tvar cm: int = _cardinal_mask_at(x, y)",
            "\t\t\t\t\tground_layer.set_cell(Vector2i(x, y), 2, Vector2i(cm % 4, int(cm / 4.0)))",
            "\t\t\t\telse:",
            "\t\t\t\t\tvar bm: int = _blob_mask_at(x, y)",
            "\t\t\t\t\tvar coord: Vector2i = BLOB_MAP[bm] if BLOB_MAP.has(bm) else Vector2i(0, 0)",
            "\t\t\t\t\tground_layer.set_cell(Vector2i(x, y), BLOB_SOURCE_ID, coord)",
            "\t\t\telse:",
            '\t\t\t\tif PERSPECTIVE != "side_scroller":',
            "\t\t\t\t\tground_layer.set_cell(Vector2i(x, y), 1 if PERSPECTIVE != \"isometric\" else 2, Vector2i(0, 0))",
            "",
            "func _place_props() -> void:",
            "\tvar slots: Array = [Vector2i(5, 4), Vector2i(10, 2), Vector2i(3, 6)] if PERSPECTIVE == \"side_scroller\" else [Vector2i(4, 3), Vector2i(9, 3), Vector2i(4, 6), Vector2i(9, 6)]",
            "\tvar idx: int = 0",
            "\tfor pid in PROP_PATHS.keys():",
            "\t\tvar tex: Texture2D = load(PROP_PATHS[pid])",
            "\t\tif tex:",
            "\t\t\tvar holder: Node2D = StaticBody2D.new() if COLLISION_ENABLED else Node2D.new()",
            "\t\t\tholder.name = pid",
            "\t\t\tvar cell: Vector2i = slots[idx % slots.size()]",
            "\t\t\tholder.position = ground_layer.map_to_local(cell)",
            "\t\t\tvar sp := Sprite2D.new()",
            '\t\t\tsp.name = "Sprite2D"',
            "\t\t\tsp.texture = tex",
            "\t\t\tvar scale_f := (float(TILE_SIZE) * 0.88) / maxf(1.0, float(tex.get_width()))",
            "\t\t\tsp.scale = Vector2(scale_f, scale_f)",
            "\t\t\tif PROP_PIVOTS.has(pid):",
            "\t\t\t\tsp.offset = PROP_PIVOTS[pid] * tex.get_size()",
            "\t\t\tholder.add_child(sp)",
            "\t\t\tif COLLISION_ENABLED:",
            "\t\t\t\tvar cs := CollisionShape2D.new()",
            "\t\t\t\tvar circle := CircleShape2D.new()",
            f"\t\t\t\tcircle.radius = {col_r}",
            "\t\t\t\tcs.shape = circle",
            "\t\t\t\tholder.add_child(cs)",
            "\t\t\tprops_root.add_child(holder)",
            "\t\tidx += 1",
            "",
        ]),
        encoding="utf-8",
    )

    custom_planes = [p for p in (kit.get("parallax_planes") or []) if isinstance(p, dict) and p.get("visible", True)]
    ext_backdrop_lines: list[str] = []
    plane_blocks: list[str] = []
    next_res_id = 3
    if custom_planes:
        for p_idx, pl in enumerate(custom_planes):
            cid_hint = str(pl.get("compId") or "").strip()
            src_url = str(pl.get("srcUrl") or "").strip()
            rel_tex = exported_rel_map.get(cid_hint) if cid_hint else None
            if not rel_tex and src_url:
                for ck, crel in exported_rel_map.items():
                    if ck in src_url or Path(crel).name in src_url:
                        rel_tex = crel
                        break
            if not rel_tex and p_idx == 0 and has_backdrop:
                rel_tex = exported_rel_map["backdrop_parallax"]
            if not rel_tex:
                continue
            rid = f"{next_res_id}_par"
            next_res_id += 1
            ext_backdrop_lines.append(f'[ext_resource type="Texture2D" path="{res_root}/{rel_tex}" id="{rid}"]')
            pnode = _gd_escape(export_formats.to_pascal_node_name(str(pl.get("id") or f"Plane{p_idx}")) or f"Plane{p_idx}")
            mul_x = round(max(0.0, float(pl.get("mul") or 0.5)), 3)
            z_idx = -12 + p_idx
            plane_blocks.extend([
                f'\n[node name="Parallax_{pnode}" type="Parallax2D" parent="."]',
                f"z_index = {z_idx}",
                f"scroll_scale = Vector2({mul_x}, 0.15)",
                "",
                f'[node name="Sprite" type="Sprite2D" parent="Parallax_{pnode}"]',
                "position = Vector2(960, 540)",
                f'texture = ExtResource("{rid}")',
            ])
    if plane_blocks:
        ext_backdrop = "\n".join(ext_backdrop_lines) + "\n"
        backdrop_node = "\n".join(plane_blocks) + "\n"
        load_steps = next_res_id
    else:
        ext_backdrop = (
            f'[ext_resource type="Texture2D" path="{res_root}/{exported_rel_map["backdrop_parallax"]}" id="3_backdrop"]\n'
            if has_backdrop else ""
        )
        backdrop_node = (
            '\n[node name="BackdropParallax" type="Parallax2D" parent="."]\n'
            'z_index = -10\n'
            'scroll_scale = Vector2(0.25, 0.15)\n\n'
            '[node name="Backdrop" type="Sprite2D" parent="BackdropParallax"]\n'
            'position = Vector2(960, 540)\n'
            'scale = Vector2(1.88, 2.12)\n'
            'texture = ExtResource("3_backdrop")\n'
            if has_backdrop else ""
        )
        load_steps = 4 if has_backdrop else 3
    if persp == "isometric":
        origin_x = 960
        origin_y = 260
    else:
        origin_x = max(80, (1920 - ts * map_w) // 2)
        origin_y = max(70, (1080 - ts * map_h) // 2)

    demo_cells = compute_godot_tile_map_cells(
        _default_world_demo_grid(persp, map_w, map_h),
        persp,
        has_blob=has_blob,
        has_iso=has_iso,
        include_walls_in_mask=True,
    )
    packed_tile_data = pack_godot_tile_map_data(demo_cells)

    (scenes_dir / "world_demo.tscn").write_text(
        f'''[gd_scene load_steps={load_steps} format=3]

[ext_resource type="TileSet" path="{res_root}/tileset/world_tileset.tres" id="1_tileset"]
[ext_resource type="Script" path="{res_root}/scenes/world_demo.gd" id="2_script"]
{ext_backdrop}
[node name="WorldDemo" type="Node2D"]
{pixel_filter_line}script = ExtResource("2_script")
{backdrop_node}
[node name="GroundTiles" type="TileMapLayer" parent="."]
position = Vector2({origin_x}, {origin_y})
tile_set = ExtResource("1_tileset")
tile_map_data = {packed_tile_data}

[node name="PropsLayer" type="Node2D" parent="."]
position = Vector2({origin_x}, {origin_y})
y_sort_enabled = true

[node name="HUD" type="CanvasLayer" parent="."]

[node name="InfoLabel" type="Label" parent="HUD"]
offset_left = 24.0
offset_top = 18.0
offset_right = 880.0
offset_bottom = 54.0
theme_override_colors/font_color = Color(0.95, 0.96, 0.98, 1)
theme_override_colors/font_shadow_color = Color(0.05, 0.06, 0.08, 0.92)
theme_override_constants/shadow_offset_x = 1
theme_override_constants/shadow_offset_y = 1
theme_override_font_sizes/font_size = 20
text = "{_gd_escape(kit['name'])} · {persp} · {ts}px {'Diamond' if persp == 'isometric' else '47-Blob'} TileSet"
''',
        encoding="utf-8",
    )

    return [
        "tileset/world_tileset.tres",
        "scenes/world_demo.gd",
        "scenes/world_demo.tscn",
    ]


def _default_world_tile_grid(persp: str, width: int = 14, height: int = 9) -> tuple[list[list[int]], list[dict[str, Any]]]:
    grid: list[list[int]] = []
    for y in range(height):
        row: list[int] = []
        for x in range(width):
            if persp == "side_scroller":
                floor_tile = (y >= height - 2) and (x not in (6, 7))
                mid_ledge = (y == height - 4) and (4 <= x <= 8)
                top_ledge = (y == height - 6) and (9 <= x <= 12)
                row.append(1 if (floor_tile or mid_ledge or top_ledge) else 0)
            else:
                border_wall = (x == 1 or x == width - 2 or y == 1 or y == height - 2) and not (x == width // 2 and y == height - 2)
                pillar = (x == 5 and y == 4) or (x == 9 and y == 5)
                inner_court = (2 <= x <= width - 3) and (2 <= y <= height - 3)
                if border_wall or pillar:
                    row.append(2)
                elif inner_court:
                    row.append(1)
                else:
                    row.append(0)
        grid.append(row)
    return grid, [{"type": "PlayerSpawn", "id": "spawn_default", "cell_x": 3, "cell_y": 3}]


def _export_world_multi_engine(
    pack_dir: Path,
    engine: str,
    slug: str,
    kit: dict[str, Any],
    comps: list[dict[str, Any]],
    exported_rel_map: dict[str, str],
) -> list[str]:
    ts = int(kit["tile_size"])
    persp = str(kit.get("perspective") or "top_down").strip().lower()
    is_px = bool(kit.get("pixel_crisp", False))
    collision_enabled = bool(kit.get("collision_enabled", True))
    grid, base_entities = _default_world_tile_grid(persp)
    props = [c for c in comps if c.get("kind") == "prop" and c["id"] in exported_rel_map]
    entities = list(base_entities)
    for idx, pr in enumerate(props):
        entities.append({"type": "WorldProp", "id": pr["id"], "cell_x": 3 + ((idx * 3) % 8), "cell_y": 4 + (idx % 3)})

    if persp == "isometric" and exported_rel_map.get("atlas_iso"):
        atlas_rel = exported_rel_map["atlas_iso"]
    elif exported_rel_map.get("atlas_blob"):
        atlas_rel = exported_rel_map["atlas_blob"]
    else:
        atlas_rel = exported_rel_map.get("atlas_autotile") or "textures/tiles/atlas_autotile.png"
    atlas_p = (pack_dir / atlas_rel)
    if atlas_p.is_file():
        with Image.open(atlas_p) as aim:
            aw, ah = aim.size
    else:
        aw, ah = ts * 4, ts * 4
    eff_th = max(16, ts // 2) if (persp == "isometric" and atlas_rel.endswith("atlas_iso.png")) else ts
    atlas_tile_count = max(1, aw // max(1, ts)) * max(1, ah // max(1, eff_th))

    created: list[str] = []
    if engine == "ldtk":
        ldir = pack_dir / "ldtk"
        ldir.mkdir(parents=True, exist_ok=True)
        ldtk_doc = engine_integrations.build_ldtk_project_json(
            name=kit["name"],
            tile_size=ts,
            perspective=persp,
            tile_grid=grid,
            tileset_rel_path=f"../{atlas_rel}",
            tileset_px_size=(aw, ah),
            entities=entities,
            collision_enabled=collision_enabled,
            world_id=kit["id"],
        )
        lrel = f"ldtk/{slug}.ldtk"
        (pack_dir / lrel).write_text(json.dumps(ldtk_doc, indent=2), encoding="utf-8")
        created.append(lrel)
    elif engine == "tiled":
        tdir = pack_dir / "tiled"
        tdir.mkdir(parents=True, exist_ok=True)
        tsx_rel = f"tiled/{slug}.tsx"
        tmx_rel = f"tiled/{slug}.tmx"
        (pack_dir / tsx_rel).write_text(
            engine_integrations.build_tiled_tsx_xml(
                name=kit["name"],
                tile_size=ts,
                image_rel_path=f"../{atlas_rel}",
                image_w=aw,
                image_h=ah,
                collision_enabled=collision_enabled,
                perspective=persp,
            ),
            encoding="utf-8",
        )
        (pack_dir / tmx_rel).write_text(
            engine_integrations.build_tiled_tmx_xml(
                name=kit["name"],
                tile_size=ts,
                perspective=persp,
                tile_grid=grid,
                tsx_rel_path=f"{slug}.tsx",
                entities=entities,
                tile_count=atlas_tile_count,
            ),
            encoding="utf-8",
        )
        created.extend([tsx_rel, tmx_rel])
    elif engine == "unity":
        short_slug = slug[:18].strip("_-") or "world"
        u_root = pack_dir / "unity" / "Assets" / "GameAssetStudio" / "Worlds" / short_slug
        u_tex = u_root / "Textures"
        u_ed = pack_dir / "unity" / "Assets" / "Editor"
        u_tex.mkdir(parents=True, exist_ok=True)
        u_ed.mkdir(parents=True, exist_ok=True)

        tex_entries: list[dict[str, Any]] = []
        eff_unity_comps = list(comps)
        existing_unity_ids = {c["id"] for c in eff_unity_comps}
        for sub_id in exported_rel_map:
            if sub_id not in existing_unity_ids:
                eff_unity_comps.append({"id": sub_id, "kind": "atlas" if "atlas" in sub_id else "tile"})
        for comp in eff_unity_comps:
            rel = exported_rel_map.get(comp["id"])
            if not rel or not (pack_dir / rel).is_file():
                continue
            src = pack_dir / rel
            dst = u_tex / src.name
            shutil.copy2(src, dst)
            with Image.open(dst) as cim:
                cw, ch = cim.size
            frames: list[dict[str, Any]] | None = None
            if comp["id"] == "atlas_autotile":
                cols_a = max(1, cw // ts)
                rows_a = max(1, ch // ts)
                frames = [
                    {"name": f"tile_{r * cols_a + c}", "x": c * ts, "y": r * ts, "w": ts, "h": ts}
                    for r in range(rows_a) for c in range(cols_a)
                ]
            guid = engine_integrations.deterministic_guid(f"world:{kit['id']}:{comp['id']}:{src.name}")
            meta_txt, _ = engine_integrations.build_unity_sprite_meta(
                guid,
                width=cw,
                height=ch,
                frames=frames,
                ppu=ts,
                pivot_x=float(comp.get("pivot_x") or 0.5),
                pivot_y=float(comp.get("pivot_y") or 0.5),
                pixel_crisp=is_px,
                sprite_prefix=comp["id"],
            )
            (u_tex / f"{src.name}.meta").write_text(meta_txt, encoding="utf-8")
            tex_rel = f"unity/Assets/GameAssetStudio/Worlds/{short_slug}/Textures/{src.name}"
            created.extend([tex_rel, f"{tex_rel}.meta"])
            tex_entries.append({"id": comp["id"], "kind": comp["kind"], "guid": guid, "file": src.name})

        um_rel = f"unity/Assets/GameAssetStudio/Worlds/{short_slug}/world_unity_manifest.json"
        (pack_dir / um_rel).write_text(
            json.dumps({"world_id": kit["id"], "tile_size": ts, "perspective": persp, "tile_grid": grid, "textures": tex_entries}, indent=2),
            encoding="utf-8",
        )
        created.append(um_rel)
        pascal = engine_integrations.safe_cs_identifier(f"ImportWorld_{short_slug}", "ImportWorld")
        cs_rel = f"unity/Assets/Editor/{pascal}.cs"
        (pack_dir / cs_rel).write_text(
            engine_integrations.build_unity_editor_importer_cs(
                pascal,
                f"Tools/GameAssetStudio/Worlds/{pascal}",
                asset_root=f"Assets/GameAssetStudio/Worlds/{short_slug}",
                is_world=True,
                extra_json_rel=f"Assets/GameAssetStudio/Worlds/{short_slug}/world_unity_manifest.json",
            ),
            encoding="utf-8",
        )
        created.append(cs_rel)
    return created


def export_world_kit_pack(
    worlds_root: Path,
    packs_root: Path,
    kit_id: str,
    *,
    target_engine: str = "godot4",
    approved_only: bool = False,
    godot_res_root: str = "",
    pack_name: str = "",
) -> dict[str, Any]:
    engine = str(target_engine or "godot4").strip().lower()
    if engine not in SUPPORTED_ENGINES:
        raise ValueError(f"Unsupported export target_engine {engine!r}; supported: {SUPPORTED_ENGINES}")

    kit = world_kit.get_world_kit(worlds_root, kit_id)
    if kit is None:
        raise FileNotFoundError(f"Unknown world kit: {kit_id}")
    kdir = world_kit.safe_world_dir(worlds_root, kit_id)

    comps = [c for c in kit.get("components", []) if c.get("status") == "ready"]
    if approved_only:
        comps = [c for c in comps if c.get("review_state") == "approved"]
    if not comps:
        raise ValueError("No matching approved/ready world components found to export")

    by_id = {c["id"]: c for c in comps}
    tile_substitutions: dict[str, str] = {}
    primary_cand = by_id.get("tile_primary") or by_id.get("tile_variant_a")
    secondary_cand = by_id.get("tile_secondary") or by_id.get("tile_variant_b") or primary_cand
    if approved_only and engine != "generic":
        if primary_cand is None and "atlas_autotile" not in by_id:
            raise ValueError(
                "Approved-only world export requires at least one approved terrain tile (`tile_primary`, `tile_variant_a`, or `atlas_autotile`)"
            )

    slug = world_kit.sanitize_slug(pack_name or f"{kit['id']}_{engine}")[:20].strip("_-") or "world"
    ts_utc = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    pack_id = f"{ts_utc}_{slug}"
    res_root = export_formats.normalize_godot_res_root(godot_res_root, slug) if engine == "godot4" else None

    packs_root.mkdir(parents=True, exist_ok=True)
    pack_dir = (packs_root / pack_id).resolve()
    pack_dir.mkdir(parents=True, exist_ok=True)

    exported_rel_map: dict[str, str] = {}
    tex_files: list[str] = []
    for comp in comps:
        src = (kdir / comp["file"]).resolve()
        if not src.is_file():
            continue
        subdir = "tiles" if comp["group"] in ("tiles", "atlas") else comp["group"]
        dest_rel = f"textures/{subdir}/{src.name}"
        dest = pack_dir / dest_rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        exported_rel_map[comp["id"]] = dest_rel
        tex_files.append(dest_rel)

    tile_px = int(kit["tile_size"])
    persp = str(kit.get("perspective") or "top_down").strip().lower()
    is_px = bool(kit.get("pixel_crisp", False))

    if approved_only and engine != "generic":
        if "tile_primary" not in exported_rel_map:
            if primary_cand is not None and primary_cand["id"] in exported_rel_map:
                p_sub_src = pack_dir / exported_rel_map[primary_cand["id"]]
                p_sub_dest = pack_dir / "textures" / "tiles" / "tile_primary.png"
                p_sub_dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p_sub_src, p_sub_dest)
                exported_rel_map["tile_primary"] = "textures/tiles/tile_primary.png"
                tex_files.append("textures/tiles/tile_primary.png")
                tile_substitutions["tile_primary"] = primary_cand["id"]
            elif "atlas_autotile" in exported_rel_map:
                a_src = pack_dir / exported_rel_map["atlas_autotile"]
                if a_src.is_file():
                    with Image.open(a_src) as aim:
                        p_crop = aim.crop((tile_px * 3, tile_px * 3, tile_px * 4, tile_px * 4))
                        p_sub_dest = pack_dir / "textures" / "tiles" / "tile_primary.png"
                        p_sub_dest.parent.mkdir(parents=True, exist_ok=True)
                        p_crop.save(p_sub_dest, "PNG")
                    exported_rel_map["tile_primary"] = "textures/tiles/tile_primary.png"
                    tex_files.append("textures/tiles/tile_primary.png")
                    tile_substitutions["tile_primary"] = "cropped_from_atlas_autotile"

        if "tile_secondary" not in exported_rel_map:
            if secondary_cand is not None and secondary_cand["id"] in exported_rel_map:
                s_sub_src = pack_dir / exported_rel_map[secondary_cand["id"]]
                s_sub_dest = pack_dir / "textures" / "tiles" / "tile_secondary.png"
                s_sub_dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(s_sub_src, s_sub_dest)
                exported_rel_map["tile_secondary"] = "textures/tiles/tile_secondary.png"
                tex_files.append("textures/tiles/tile_secondary.png")
                tile_substitutions["tile_secondary"] = secondary_cand["id"]
            elif "atlas_autotile" in exported_rel_map:
                a_src = pack_dir / exported_rel_map["atlas_autotile"]
                if a_src.is_file():
                    with Image.open(a_src) as aim:
                        s_crop = aim.crop((0, 0, tile_px, tile_px))
                        s_sub_dest = pack_dir / "textures" / "tiles" / "tile_secondary.png"
                        s_sub_dest.parent.mkdir(parents=True, exist_ok=True)
                        s_crop.save(s_sub_dest, "PNG")
                    exported_rel_map["tile_secondary"] = "textures/tiles/tile_secondary.png"
                    tex_files.append("textures/tiles/tile_secondary.png")
                    tile_substitutions["tile_secondary"] = "cropped_from_atlas_autotile"

        if "atlas_autotile" not in exported_rel_map:
            p_exp = pack_dir / exported_rel_map.get("tile_primary", "textures/tiles/tile_primary.png")
            s_exp = pack_dir / exported_rel_map.get("tile_secondary", "textures/tiles/tile_secondary.png")
            if p_exp.is_file() and s_exp.is_file():
                with Image.open(p_exp) as pim, Image.open(s_exp) as sim:
                    atlas_im, _, _ = world_kit.build_autotile_atlas(pim, sim, tile_px, pixel_crisp=is_px)
                a_dest = pack_dir / "textures" / "tiles" / "atlas_autotile.png"
                a_dest.parent.mkdir(parents=True, exist_ok=True)
                atlas_im.save(a_dest, "PNG")
                exported_rel_map["atlas_autotile"] = "textures/tiles/atlas_autotile.png"
                tex_files.append("textures/tiles/atlas_autotile.png")
                tile_substitutions["atlas_autotile"] = "synthesized_from_approved_tiles"

    # Ensure 47-tile blob atlas (and isometric diamond atlas when isometric) are bundled for engine targets
    # or non-approved-only generic exports without leaking unapproved atlases into approved_only generic packs.
    bundle_derived_atlases = (engine in ("godot4", "unity", "ldtk", "tiled")) or (not approved_only)
    has_blob = "atlas_blob" in exported_rel_map
    blob_src = kdir / "assets" / "tiles" / "atlas_blob.png"
    blob_dest = pack_dir / "textures" / "tiles" / "atlas_blob.png"
    p_exp_path = pack_dir / "textures" / "tiles" / "tile_primary.png"
    s_exp_path = pack_dir / "textures" / "tiles" / "tile_secondary.png"
    p_src = p_exp_path if p_exp_path.is_file() else (kdir / "assets" / "tiles" / "tile_primary.png")
    s_src = s_exp_path if s_exp_path.is_file() else (kdir / "assets" / "tiles" / "tile_secondary.png")
    if bundle_derived_atlases and not has_blob:
        if blob_src.is_file() and not tile_substitutions:
            blob_dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(blob_src, blob_dest)
            has_blob = True
        elif p_src.is_file() and s_src.is_file():
            blob_dest.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(p_src) as pim, Image.open(s_src) as sim:
                world_kit.build_blob_autotile_atlas(pim, sim, tile_px, perspective=persp, pixel_crisp=is_px).save(blob_dest, "PNG")
            has_blob = True
        if has_blob:
            tex_files.append("textures/tiles/atlas_blob.png")
            exported_rel_map["atlas_blob"] = "textures/tiles/atlas_blob.png"

    has_iso = "atlas_iso" in exported_rel_map
    if persp == "isometric" and bundle_derived_atlases and not has_iso:
        iso_src = kdir / "assets" / "tiles" / "atlas_iso.png"
        iso_dest = pack_dir / "textures" / "tiles" / "atlas_iso.png"
        if iso_src.is_file() and not tile_substitutions:
            iso_dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(iso_src, iso_dest)
            has_iso = True
        elif p_src.is_file() and s_src.is_file():
            iso_dest.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(p_src) as pim, Image.open(s_src) as sim:
                world_kit.build_isometric_tile_atlas(pim, sim, tile_px, pixel_crisp=is_px).save(iso_dest, "PNG")
            has_iso = True
        if has_iso:
            tex_files.append("textures/tiles/atlas_iso.png")
            exported_rel_map["atlas_iso"] = "textures/tiles/atlas_iso.png"

    engine_files: list[str] = []
    if engine == "godot4":
        assert res_root is not None
        engine_files = _export_godot4_world_files(
            pack_dir, res_root, kit, comps, exported_rel_map, has_blob=has_blob, has_iso=has_iso
        )
    elif engine in ("unity", "ldtk", "tiled"):
        engine_files = _export_world_multi_engine(pack_dir, engine, slug, kit, comps, exported_rel_map)

    autotile_uv_map = [
        {
            "bitmask": m,
            "col": m % 4,
            "row": m // 4,
            "x_px": (m % 4) * tile_px,
            "y_px": (m // 4) * tile_px,
            "north": bool(m & 1),
            "east": bool(m & 2),
            "south": bool(m & 4),
            "west": bool(m & 8),
        }
        for m in range(16)
    ]
    blob_uv_map = [
        {
            "bitmask": m,
            "col": col,
            "row": row,
            "x_px": col * tile_px,
            "y_px": row * tile_px,
        }
        for m, (col, row) in world_kit.BLOB_47_COORDS.items()
    ]

    if engine == "godot4":
        assert res_root is not None
        import_sidecars = export_formats.write_godot_import_sidecars_for_pack(
            pack_dir,
            res_root,
            pixel_crisp=is_px,
        )
        engine_files.extend(s for s in import_sidecars if s not in engine_files)

    manifest_out = {
        "schema_version": 1,
        "pack_id": pack_id,
        "kit_id": kit["id"],
        "name": kit["name"],
        "perspective": persp,
        "tile_size": tile_px,
        "pixel_crisp": is_px,
        "autotile_mode": "isometric_diamond" if persp == "isometric" else "blob47",
        "collision_enabled": bool(kit.get("collision_enabled", True)),
        "target_engine": engine,
        "godot_res_root": res_root,
        "tileset_path": f"{res_root}/tileset/world_tileset.tres" if engine == "godot4" else None,
        "demo_scene_path": f"{res_root}/scenes/world_demo.tscn" if engine == "godot4" else None,
        "blob_atlas_file": "textures/tiles/atlas_blob.png" if has_blob else None,
        "iso_atlas_file": "textures/tiles/atlas_iso.png" if has_iso else None,
        "autotile_bitmask_map": autotile_uv_map,
        "blob_autotile_bitmask_map": blob_uv_map,
        "components": [
            {
                "id": c["id"],
                "name": c["name"],
                "group": c["group"],
                "kind": c["kind"],
                "file": exported_rel_map[c["id"]],
                "width": c["width"],
                "height": c["height"],
                "seam_delta": c.get("seam_delta"),
                "qa_score": c.get("qa_score"),
                "review_state": c["review_state"],
            }
            for c in comps
            if c["id"] in exported_rel_map
        ],
        "engine_files": engine_files,
        "texture_files": tex_files,
        "tile_substitutions": tile_substitutions,
    }
    (pack_dir / "world_manifest.json").write_text(json.dumps(manifest_out, indent=2), encoding="utf-8")

    if engine == "godot4":
        assert res_root is not None
        subpath = res_root[len("res://"):]
        (pack_dir / "GODOT_IMPORT_README.md").write_text(
            f"# {kit['name']} — Godot 4 World Kit ({persp})\n\n"
            f"- **Expected Resource Path:** `{res_root}`\n"
            f"- **TileSet:** `{res_root}/tileset/world_tileset.tres` (`{tile_px}x{tile_px}`, "
            f"{'Isometric Diamond' if persp == 'isometric' else '47-Tile Blob Autotile'}, collisions={'on' if kit.get('collision_enabled', True) else 'off'})\n"
            f"- **Demo Scene:** `{res_root}/scenes/world_demo.tscn`\n\n"
            f"Extract under `{subpath}/` in your Godot 4.3+ project.\n",
            encoding="utf-8",
        )
    else:
        (pack_dir / "IMPORT_README.md").write_text(
            f"# {kit['name']} — Generic World & Tileset Pack ({persp})\n\n"
            f"- **Target Engine:** Generic PNG/JSON\n"
            f"- **Tile Size:** `{tile_px}x{tile_px}`\n"
            f"- **47-Tile Blob Atlas:** `textures/tiles/atlas_blob.png` (bitmask UV map in `world_manifest.json`)\n",
            encoding="utf-8",
        )

    zip_path = packs_root / f"{pack_id}.zip"
    all_files = sorted(p for p in pack_dir.rglob("*") if p.is_file())
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in all_files:
            arc = p.relative_to(pack_dir).as_posix()
            zf.write(p, arc, compress_type=export_formats.zip_compression_for(arc))

    return {
        "ok": True,
        "pack_id": pack_id,
        "kit_id": kit["id"],
        "target_engine": engine,
        "perspective": persp,
        "autotile_mode": manifest_out["autotile_mode"],
        "collision_enabled": manifest_out["collision_enabled"],
        "pack_dir": f"output/packs/{pack_id}",
        "download_url": f"/api/packs/{pack_id}.zip",
        "godot_res_root": res_root,
        "manifest_path": f"output/packs/{pack_id}/world_manifest.json",
        "files_count": len(all_files),
        "components_exported": len(exported_rel_map),
        "tile_substitutions": tile_substitutions,
        "godot_files": engine_files if engine == "godot4" else [],
        "engine_files": engine_files,
    }
