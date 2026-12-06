"""Slice 30: Geodesic Bone-Weighted Delaunay 2D Skinned Mesh deformation runtime."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import Delaunay

CANONICAL_WORK_SIZE = 384
DEFAULT_GEODESIC_GAMMA = 0.0032
DEFAULT_FLOOR_Y = 0.90


def _premultiplied_resize(im: Image.Image, target_wh: tuple[int, int], *, pixel_crisp: bool = False) -> Image.Image:
    """Resize RGBA image without dark matte bleed using premultiplied alpha."""
    rgba = im.convert("RGBA")
    if rgba.size == target_wh:
        return rgba
    if pixel_crisp:
        return rgba.resize(target_wh, Image.Resampling.NEAREST)
    arr = np.asarray(rgba, dtype=np.float32) / 255.0
    a = arr[:, :, 3:4]
    premul = np.concatenate([arr[:, :, :3] * a, a], axis=2)
    chans = [
        Image.fromarray(np.clip(premul[:, :, c] * 255.0, 0.0, 255.0).round().astype(np.uint8), "L").resize(
            target_wh, Image.Resampling.LANCZOS
        )
        for c in range(4)
    ]
    merged = np.stack([np.asarray(ch, dtype=np.float32) / 255.0 for ch in chans], axis=2)
    out_a = merged[:, :, 3]
    out_rgb = np.zeros_like(merged[:, :, :3])
    nz = out_a > (1.0 / 255.0)
    out_rgb[nz] = np.clip(merged[nz, :3] / out_a[nz, None], 0.0, 1.0)
    out_u8 = np.zeros((target_wh[1], target_wh[0], 4), dtype=np.uint8)
    out_u8[:, :, :3] = (out_rgb * 255.0).round().astype(np.uint8)
    out_u8[:, :, 3] = np.clip(out_a * 255.0, 0.0, 255.0).round().astype(np.uint8)
    out_u8[out_u8[:, :, 3] == 0, :3] = 0
    return Image.fromarray(out_u8, "RGBA")


def normalize_sprite_to_work_canvas(
    rgba_im: Image.Image,
    *,
    work_size: int = CANONICAL_WORK_SIZE,
    pixel_crisp: bool = False,
) -> Image.Image:
    """Fit an arbitrary sprite RGBA image cleanly into a canonical square bottom-grounded workspace."""
    wsz = max(64, min(384, int(work_size)))
    rgba = rgba_im.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8)
    ys, xs = np.where(arr[:, :, 3] > 16)
    if ys.size == 0 or xs.size == 0:
        return Image.new("RGBA", (wsz, wsz), (0, 0, 0, 0))
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    fg = rgba.crop((x0, y0, x1, y1))
    max_w = max(8, int(round(wsz * 0.72)))
    max_h = max(8, int(round(wsz * 0.78)))
    scale = min(max_w / max(1, fg.width), max_h / max(1, fg.height))
    rw = max(6, int(round(fg.width * scale)))
    rh = max(6, int(round(fg.height * scale)))
    fg_scaled = _premultiplied_resize(fg, (rw, rh), pixel_crisp=pixel_crisp)
    canvas = Image.new("RGBA", (wsz, wsz), (0, 0, 0, 0))
    fx0 = (wsz - rw) // 2
    fy0 = max(4, int(round(wsz * DEFAULT_FLOOR_Y)) - rh)
    canvas.alpha_composite(fg_scaled, (fx0, fy0))
    out_arr = np.asarray(canvas, dtype=np.uint8).copy()
    out_arr[out_arr[:, :, 3] == 0, :3] = 0
    return Image.fromarray(out_arr, "RGBA")


def fit_silhouette_landmarks(
    alpha: np.ndarray,
    rig: dict[str, Any],
    *,
    bone_overrides: dict[str, list[float]] | None = None,
) -> dict[str, tuple[float, float]]:
    """Map rig bone rest coordinates proportionally onto foreground silhouette alpha + optional overrides."""
    h, w = alpha.shape[:2]
    ys, xs = np.where(alpha > 16)
    if ys.size == 0 or xs.size == 0:
        out = {
            str(b["id"]): (float(b.get("x", 0.5)), float(b.get("y", 0.5)))
            for b in (rig.get("bones") or [])
        }
    else:
        fx0, fx1 = float(xs.min()) / max(1, w), (float(xs.max()) + 1.0) / max(1, w)
        fy0, fy1 = float(ys.min()) / max(1, h), (float(ys.max()) + 1.0) / max(1, h)
        bones = list(rig.get("bones") or [])
        rig_xs = [float(b.get("x", 0.5)) for b in bones] or [0.5]
        rig_ys = [float(b.get("y", 0.5)) for b in bones] or [0.5]
        rx0, rx1 = min(rig_xs), max(rig_xs)
        ry0, ry1 = min(rig_ys), max(rig_ys)
        raw_span_y = max(0.08, ry1 - ry0)
        # Humanoid rig head.y sits near neck/head-center rather than the top hairline of the skull;
        # pad top rig bound upward so shoulders/cape land below the head instead of inside the skull.
        if str(rig.get("archetype") or "humanoid").strip().lower() == "humanoid":
            ry0 = ry0 - 0.16 * raw_span_y
        r_span_x = max(0.08, rx1 - rx0)
        r_span_y = max(0.08, ry1 - ry0)
        f_span_x = max(0.10, fx1 - fx0)
        f_span_y = max(0.10, fy1 - fy0)

        # Compute core trunk horizontal span (columns with vertical foreground thickness >= 55% of peak)
        # so asymmetric protruding weapons, capes, or held lanterns do not drag axial/leg joints off-body.
        fg_2d = alpha > 16
        col_counts = np.sum(fg_2d, axis=0)
        max_col = int(np.max(col_counts)) if col_counts.size else 0
        trunk_cols = np.where(col_counts >= max(4, int(max_col * 0.55)))[0]
        if trunk_cols.size >= 4:
            tx0 = float(trunk_cols.min()) / max(1, w)
            tx1 = (float(trunk_cols.max()) + 1.0) / max(1, w)
        else:
            tx0, tx1 = fx0, fx1
        cx_trunk = 0.5 * (tx0 + tx1)
        trunk_span_x = max(0.06, tx1 - tx0)

        sy0 = max(0, min(h - 1, int(round((fy0 + 0.22 * f_span_y) * h))))
        sy1 = max(sy0 + 2, min(h, int(round((fy0 + 0.38 * f_span_y) * h))))
        sh_band = fg_2d[sy0:sy1, :]
        sh_band_h = max(1, sy1 - sy0)
        band_col_counts = np.sum(sh_band, axis=0)
        sh_cols = np.where((band_col_counts >= max(3, int(round(sh_band_h * 0.45)))) & (col_counts >= max(4, int(max_col * 0.30))))[0]
        if sh_cols.size >= 4:
            raw_sh_x0 = float(sh_cols.min()) / max(1, w)
            raw_sh_x1 = (float(sh_cols.max()) + 1.0) / max(1, w)
            sh_x0 = max(tx0 - 0.25 * trunk_span_x, raw_sh_x0)
            sh_x1 = min(tx1 + 0.25 * trunk_span_x, raw_sh_x1)
        else:
            sh_x0, sh_x1 = tx0, tx1

        arm_socket_keys = ("arm", "weapon", "shield", "wing", "cape")
        cx_r_rig = float(next((b["x"] for b in bones if b.get("id") in ("torso", "body", "pelvis")), 0.5))

        out = {}
        for b in bones:
            bid = str(b.get("id") or "")
            bx = float(b.get("x", 0.5))
            by = float(b.get("y", 0.5))
            ny = fy0 + ((by - ry0) / r_span_y) * f_span_y * 0.94
            if bid == "root":
                nx = cx_trunk
                ny = fy1
            elif ("arm" in bid or "shoulder" in bid) and not any(k in bid for k in ("weapon", "shield", "wing", "cape")):
                # Keep shoulder/arm anchors on upper-torso silhouette (22%..38%) so outstretched blades don't pull shoulders
                if bx >= cx_r_rig:
                    t_right = (bx - cx_r_rig) / max(0.05, rx1 - cx_r_rig)
                    nx = cx_trunk + t_right * max(0.04, sh_x1 - cx_trunk) * 0.92
                else:
                    t_left = (cx_r_rig - bx) / max(0.05, cx_r_rig - rx0)
                    nx = cx_trunk - t_left * max(0.04, cx_trunk - sh_x0) * 0.92
            elif any(k in bid for k in arm_socket_keys):
                if bx >= cx_r_rig:
                    t_right = (bx - cx_r_rig) / max(0.05, rx1 - cx_r_rig)
                    nx = cx_trunk + t_right * max(0.04, fx1 - cx_trunk) * 0.88
                else:
                    t_left = (cx_r_rig - bx) / max(0.05, cx_r_rig - rx0)
                    nx = cx_trunk - t_left * max(0.04, cx_trunk - fx0) * 0.88
            else:
                # Keep axial & leg bones anchored firmly inside core body trunk
                nx = cx_trunk + ((bx - cx_r_rig) / max(0.12, trunk_span_x)) * trunk_span_x * 0.85
            out[bid] = (
                round(max(0.02, min(0.98, nx)), 4),
                round(max(0.02, min(0.98, ny)), 4),
            )

    if isinstance(bone_overrides, dict):
        for bid, xy in bone_overrides.items():
            if bid in out and isinstance(xy, (list, tuple)) and len(xy) >= 2:
                try:
                    ox = float(xy[0])
                    oy = float(xy[1])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(ox) and math.isfinite(oy):
                    out[bid] = (
                        round(max(0.01, min(0.99, ox)), 4),
                        round(max(0.01, min(0.99, oy)), 4),
                    )
    return out


def _build_fg_pixel_graph(fg_mask: np.ndarray) -> tuple[csr_matrix, np.ndarray, np.ndarray]:
    """Build 8-connected weighted CSR adjacency over True pixels in fg_mask."""
    h, w = fg_mask.shape
    fg_idx = np.full((h, w), -1, dtype=np.int32)
    fg_ys, fg_xs = np.where(fg_mask)
    n_fg = int(fg_ys.size)
    if n_fg == 0:
        return csr_matrix((0, 0), dtype=np.float32), fg_idx, np.zeros((0, 2), dtype=np.float32)

    fg_idx[fg_ys, fg_xs] = np.arange(n_fg, dtype=np.int32)
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    offsets = [
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, 1.4142135),
        (-1, 1, 1.4142135),
        (1, -1, 1.4142135),
        (1, 1, 1.4142135),
    ]
    for dy, dx, dist in offsets:
        y_src_0 = max(0, -dy)
        y_src_1 = min(h, h - dy)
        x_src_0 = max(0, -dx)
        x_src_1 = min(w, w - dx)
        src_slice = fg_idx[y_src_0:y_src_1, x_src_0:x_src_1]
        dst_slice = fg_idx[y_src_0 + dy:y_src_1 + dy, x_src_0 + dx:x_src_1 + dx]
        valid = (src_slice >= 0) & (dst_slice >= 0)
        if np.any(valid):
            s = src_slice[valid]
            t = dst_slice[valid]
            rows.append(s)
            cols.append(t)
            vals.append(np.full(s.size, dist, dtype=np.float32))

    if not rows:
        coords = np.stack([fg_xs.astype(np.float32), fg_ys.astype(np.float32)], axis=1)
        return csr_matrix((n_fg, n_fg), dtype=np.float32), fg_idx, coords

    r_all = np.concatenate(rows)
    c_all = np.concatenate(cols)
    v_all = np.concatenate(vals)
    graph = csr_matrix((v_all, (r_all, c_all)), shape=(n_fg, n_fg), dtype=np.float32)
    coords = np.stack([fg_xs.astype(np.float32), fg_ys.astype(np.float32)], axis=1)
    return graph, fg_idx, coords


def build_geodesic_skinned_mesh(
    rgba_im: Image.Image,
    rig: dict[str, Any],
    *,
    bone_overrides: dict[str, list[float]] | None = None,
    grid_step: int = 10,
    boundary_step: int = 6,
    geodesic_gamma: float = DEFAULT_GEODESIC_GAMMA,
    work_size: int = CANONICAL_WORK_SIZE,
    pixel_crisp: bool = False,
    top_k: int = 3,
    already_canonical: bool = False,
) -> tuple[dict[str, Any], Image.Image]:
    """Build a Delaunay triangulated mesh with foreground-interior Dijkstra geodesic bone weights."""
    if already_canonical:
        rgba = rgba_im.convert("RGBA")
        if rgba.width != rgba.height:
            canonical = normalize_sprite_to_work_canvas(rgba, work_size=work_size, pixel_crisp=pixel_crisp)
        else:
            canonical = _premultiplied_resize(rgba, (work_size, work_size), pixel_crisp=pixel_crisp)
    else:
        canonical = normalize_sprite_to_work_canvas(rgba_im, work_size=work_size, pixel_crisp=pixel_crisp)

    w, h = canonical.size
    arr = np.asarray(canonical, dtype=np.uint8)
    alpha = arr[:, :, 3]
    fg_mask = alpha > 16
    fg_ys, fg_xs = np.where(fg_mask)
    if fg_ys.size < 16:
        return ({
            "schema_version": 1,
            "width": w,
            "height": h,
            "bone_ids": [],
            "rest_pose_px": {},
            "vertices": [],
            "uvs": [],
            "triangles": [],
            "weights": [],
        }, canonical)

    # Dilate mesh containment mask 1 px outside foreground so convex outline corners never get clipped
    render_mask = ndimage.binary_dilation(fg_mask, iterations=1)

    landmarks = fit_silhouette_landmarks(alpha, rig, bone_overrides=bone_overrides)
    bones = list(rig.get("bones") or [])
    deform_bones = [b for b in bones if str(b.get("id") or "") != "root"]
    if not deform_bones:
        deform_bones = bones
    bone_ids = [str(b["id"]) for b in deform_bones]

    # Sample evenly-spaced vertices along 1-px outer silhouette wrap + convex corners via greedy blue-noise spacing
    outer_contour = render_mask & (~fg_mask)
    cy, cx = np.where(outer_contour)
    pts_list: list[tuple[float, float]] = []
    if cy.size > 0:
        eff_bstep = max(3, min(int(boundary_step), 4))
        min_sep_sq = float(eff_bstep ** 2)
        chosen_bound: list[tuple[float, float]] = []
        # Prioritize silhouette extremity corners first so bounding corners are always preserved
        order_pts = list(zip(cx.tolist(), cy.tolist()))
        for fx_c, fy_c in order_pts:
            if not any((fx_c - ox) ** 2 + (fy_c - oy) ** 2 < min_sep_sq for ox, oy in chosen_bound):
                chosen_bound.append((float(fx_c), float(fy_c)))
        pts_list.extend(chosen_bound)

    gstep = max(4, int(grid_step))
    x0, y0, x1, y1 = int(fg_xs.min()), int(fg_ys.min()), int(fg_xs.max()), int(fg_ys.max())
    for gy in range(max(0, y0 + 2), min(h, y1), gstep):
        for gx in range(max(0, x0 + 2), min(w, x1), gstep):
            if fg_mask[gy, gx]:
                pts_list.append((float(gx), float(gy)))

    # Add foreground-snapped landmark joints so triangles articulate cleanly around joints
    fg_coords_f = np.stack([fg_xs.astype(np.float32), fg_ys.astype(np.float32)], axis=1)
    bone_fg_indices: list[int] = []
    rest_pose_px: dict[str, dict[str, float]] = {}
    for bid in bone_ids:
        nx, ny = landmarks.get(bid, (0.5, 0.5))
        px = max(0.0, min(float(w - 1), nx * w))
        py = max(0.0, min(float(h - 1), ny * h))
        rest_pose_px[bid] = {"x": round(px, 3), "y": round(py, 3)}
        d2 = (fg_coords_f[:, 0] - px) ** 2 + (fg_coords_f[:, 1] - py) ** 2
        nearest_fg = int(np.argmin(d2))
        bone_fg_indices.append(nearest_fg)
        pts_list.append((float(fg_coords_f[nearest_fg, 0]), float(fg_coords_f[nearest_fg, 1])))

    # Deduplicate vertices rounded to 0.5 px
    dedup: dict[tuple[int, int], tuple[float, float]] = {}
    for vx, vy in pts_list:
        key = (int(round(vx * 2.0)), int(round(vy * 2.0)))
        if key not in dedup:
            dedup[key] = (round(vx, 3), round(vy, 3))
    vertices = list(dedup.values())
    if len(vertices) < 4:
        return ({
            "schema_version": 1,
            "width": w,
            "height": h,
            "bone_ids": bone_ids,
            "rest_pose_px": rest_pose_px,
            "vertices": [],
            "uvs": [],
            "triangles": [],
            "weights": [],
        }, canonical)

    pts_np = np.asarray(vertices, dtype=np.float64)
    tri = Delaunay(pts_np)

    # Prune exterior gap triangles strictly against render_mask along (0.25, 0.5, 0.75) without 3x3 dilation
    valid_tris: list[list[int]] = []
    for simplex in tri.simplices:
        i0, i1, i2 = int(simplex[0]), int(simplex[1]), int(simplex[2])
        p0, p1, p2 = pts_np[i0], pts_np[i1], pts_np[i2]
        # Skip nearly degenerate sliver triangles
        area2 = abs((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]))
        if area2 < 2.0:
            continue
        bcx = max(0, min(w - 1, int(round((p0[0] + p1[0] + p2[0]) / 3.0))))
        bcy = max(0, min(h - 1, int(round((p0[1] + p1[1] + p2[1]) / 3.0))))
        if not render_mask[bcy, bcx]:
            continue
        mids_ok = True
        for ma, mb in ((p0, p1), (p1, p2), (p2, p0)):
            for frac in (0.25, 0.5, 0.75):
                mx = max(0, min(w - 1, int(round(ma[0] * (1.0 - frac) + mb[0] * frac))))
                my = max(0, min(h - 1, int(round(ma[1] * (1.0 - frac) + mb[1] * frac))))
                if not render_mask[my, mx]:
                    mids_ok = False
                    break
            if not mids_ok:
                break
        if mids_ok:
            valid_tris.append([i0, i1, i2])

    # Run foreground-interior 8-connected Dijkstra from every deforming bone simultaneously
    graph, fg_idx_map, _ = _build_fg_pixel_graph(fg_mask)
    if graph.shape[0] > 0 and bone_fg_indices:
        geo_dists = dijkstra(graph, directed=False, indices=bone_fg_indices, min_only=False)
        if geo_dists.ndim == 1:
            geo_dists = geo_dists[None, :]
    else:
        geo_dists = np.zeros((len(bone_ids), max(1, fg_ys.size)), dtype=np.float64)

    finite_mask = np.isfinite(geo_dists)
    max_finite_geo = float(np.max(geo_dists[finite_mask])) if np.any(finite_mask) else float(max(w, h))

    # Map each vertex to its nearest foreground pixel and look up geodesic distances to every bone
    gamma = max(1e-5, float(geodesic_gamma))
    k_keep = max(1, min(len(bone_ids), int(top_k)))
    weights_out: list[list[list[float]]] = []
    uvs_out: list[list[float]] = []

    for vx, vy in vertices:
        uvs_out.append([round(vx / float(max(1, w - 1)), 6), round(vy / float(max(1, h - 1)), 6)])
        ix = max(0, min(w - 1, int(round(vx))))
        iy = max(0, min(h - 1, int(round(vy))))
        fg_i = int(fg_idx_map[iy, ix])
        if fg_i < 0:
            d2 = (fg_coords_f[:, 0] - vx) ** 2 + (fg_coords_f[:, 1] - vy) ** 2
            fg_i = int(np.argmin(d2))

        raw_w: list[tuple[int, float]] = []
        for b_idx, bid in enumerate(bone_ids):
            dg = float(geo_dists[b_idx, fg_i])
            if not math.isfinite(dg):
                # Disconnected pixel island fallback: penalize strongly relative to connected paths
                bx_p = rest_pose_px[bid]["x"]
                by_p = rest_pose_px[bid]["y"]
                euclid = math.hypot(vx - bx_p, vy - by_p)
                dg = max_finite_geo + 2.0 * euclid
            raw_w.append((b_idx, math.exp(-gamma * (dg * dg))))

        raw_w.sort(key=lambda item: item[1], reverse=True)
        top = raw_w[:k_keep]
        tot = sum(val for _, val in top)
        if tot <= 1e-12:
            # Pure nearest-bone fallback if underflowed
            best_b = min(
                range(len(bone_ids)),
                key=lambda bi: math.hypot(
                    vx - rest_pose_px[bone_ids[bi]]["x"],
                    vy - rest_pose_px[bone_ids[bi]]["y"],
                ),
            )
            weights_out.append([[int(best_b), 1.0]])
        else:
            normed = [[int(bi), round(val / tot, 5)] for bi, val in top if val / tot >= 1e-4]
            if not normed:
                normed = [[int(top[0][0]), 1.0]]
            # Exact sum correction on dominant weight
            s_w = sum(x[1] for x in normed)
            if s_w > 0:
                normed[0][1] = round(normed[0][1] + (1.0 - s_w), 5)
            weights_out.append(normed)

    # Reject any remaining triangles spanning opposing left/right (front_*/back_*) limbs across transparent gaps
    dom_bid_per_v = [
        bone_ids[int(weights_out[vi][0][0])] if weights_out[vi] and bone_ids else ""
        for vi in range(len(vertices))
    ]
    filtered_tris: list[list[int]] = []
    for t in valid_tris:
        i0, i1, i2 = t
        tri_bids = {dom_bid_per_v[i0], dom_bid_per_v[i1], dom_bid_per_v[i2]}
        has_front = any(bid.startswith("front_") for bid in tri_bids)
        has_back = any(bid.startswith("back_") for bid in tri_bids)
        if has_front and has_back:
            p0, p1, p2 = pts_np[i0], pts_np[i1], pts_np[i2]
            bcx = max(0, min(w - 1, int(round((p0[0] + p1[0] + p2[0]) / 3.0))))
            bcy = max(0, min(h - 1, int(round((p0[1] + p1[1] + p2[1]) / 3.0))))
            crosses_gap = not fg_mask[bcy, bcx]
            if not crosses_gap:
                for va, vb in ((i0, i1), (i1, i2), (i2, i0)):
                    ba, bb = dom_bid_per_v[va], dom_bid_per_v[vb]
                    if (ba.startswith("front_") and bb.startswith("back_")) or (ba.startswith("back_") and bb.startswith("front_")):
                        pa, pb = pts_np[va], pts_np[vb]
                        mx = max(0, min(w - 1, int(round(0.5 * (pa[0] + pb[0])))))
                        my = max(0, min(h - 1, int(round(0.5 * (pa[1] + pb[1])))))
                        if not fg_mask[my, mx]:
                            crosses_gap = True
                            break
            if crosses_gap:
                continue
        filtered_tris.append(t)

    mesh_dict = {
        "schema_version": 1,
        "width": w,
        "height": h,
        "bone_ids": bone_ids,
        "rest_pose_px": rest_pose_px,
        "vertices": [[round(float(x), 3), round(float(y), 3)] for x, y in vertices],
        "uvs": uvs_out,
        "triangles": filtered_tris,
        "weights": weights_out,
    }
    return mesh_dict, canonical


def _compute_deformed_vertices(
    mesh: dict[str, Any],
    pose: dict[str, dict[str, Any]],
    *,
    out_size: int,
    flip_w: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply Linear Blend Skinning (LBS) using delta transforms relative to rest_pose_px."""
    verts = np.asarray(mesh.get("vertices") or [], dtype=np.float32)
    if verts.size == 0:
        return verts, np.zeros((0,), dtype=np.int32)

    mw = float(max(1, int(mesh.get("width") or CANONICAL_WORK_SIZE)))
    mh = float(max(1, int(mesh.get("height") or CANONICAL_WORK_SIZE)))
    bone_ids: list[str] = list(mesh.get("bone_ids") or [])
    rest_px = mesh.get("rest_pose_px") or {}
    scale_x_out = float(out_size) / mw
    scale_y_out = float(out_size) / mh

    # Per-bone 2x3 affine delta maps canonical work_px -> canonical deformed work_px (in East coords, then flip if flip_w)
    bone_mats = np.zeros((max(1, len(bone_ids)), 2, 3), dtype=np.float32)
    bone_z = np.full((max(1, len(bone_ids)),), 40, dtype=np.int32)
    for b_idx, bid in enumerate(bone_ids):
        rp = rest_px.get(bid) or {"x": mw * 0.5, "y": mh * 0.5}
        rx = float(rp["x"])
        ry = float(rp["y"])
        bp = pose.get(bid)
        if not bp:
            bone_mats[b_idx] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
            continue
        wx_norm = float(bp.get("world_x", rx / mw))
        wy_norm = float(bp.get("world_y", ry / mh))
        rx_pose_norm = float(bp.get("rest_x", rx / mw))
        ry_pose_norm = float(bp.get("rest_y", ry / mh))
        # When flip_w=True, pose rest/world coords & angles are mirrored around X=0.5.
        # Compute displacement relative to bp's own rest position so rest (idle t=0) is exact identity!
        if flip_w:
            wx_unflip = (1.0 - wx_norm) * mw
            rest_x_unflip = (1.0 - rx_pose_norm) * mw
            ang_unflip_rad = math.radians(-float(bp.get("world_angle_deg", 0.0)))
        else:
            wx_unflip = wx_norm * mw
            rest_x_unflip = rx_pose_norm * mw
            ang_unflip_rad = math.radians(float(bp.get("world_angle_deg", 0.0)))

        target_x = rx + (wx_unflip - rest_x_unflip)
        target_y = ry + (wy_norm * mh - ry_pose_norm * mh)

        cs = math.cos(ang_unflip_rad)
        sn = math.sin(ang_unflip_rad)
        sx = float(bp.get("sx", 1.0))
        sy = float(bp.get("sy", 1.0))
        a = cs * sx
        b = -sn * sy
        c = sn * sx
        d = cs * sy
        tx = target_x - (a * rx + b * ry)
        ty = target_y - (c * rx + d * ry)
        bone_mats[b_idx] = [[a, b, tx], [c, d, ty]]
        bone_z[b_idx] = int(bp.get("z", 40))

    n_v = verts.shape[0]
    def_verts = np.zeros((n_v, 2), dtype=np.float32)
    dom_z = np.full((n_v,), 40, dtype=np.int32)
    weights_list = mesh.get("weights") or []
    vx = verts[:, 0]
    vy = verts[:, 1]

    for v_i in range(n_v):
        w_entries = weights_list[v_i] if v_i < len(weights_list) else [[0, 1.0]]
        acc_x = 0.0
        acc_y = 0.0
        best_w = -1.0
        best_z = 40
        px_v = float(vx[v_i])
        py_v = float(vy[v_i])
        for b_idx, w_val in w_entries:
            bi = int(b_idx)
            wv = float(w_val)
            m = bone_mats[bi]
            acc_x += wv * (float(m[0, 0]) * px_v + float(m[0, 1]) * py_v + float(m[0, 2]))
            acc_y += wv * (float(m[1, 0]) * px_v + float(m[1, 1]) * py_v + float(m[1, 2]))
            if wv > best_w:
                best_w = wv
                best_z = int(bone_z[bi])
        def_verts[v_i, 0] = acc_x
        def_verts[v_i, 1] = acc_y
        dom_z[v_i] = best_z

    if flip_w:
        def_verts[:, 0] = mw - def_verts[:, 0]
    def_verts[:, 0] *= scale_x_out
    def_verts[:, 1] *= scale_y_out
    return def_verts, dom_z


def rasterize_skinned_mesh(
    rgba_im: Image.Image,
    mesh: dict[str, Any],
    pose: dict[str, dict[str, Any]],
    *,
    out_size: int = 256,
    flip_w: bool = False,
    pixel_crisp: bool = False,
    exclude_bones: set[str] | None = None,
) -> Image.Image:
    """Vectorized premultiplied-RGBA piecewise-affine triangle rasterizer for 2D skinned meshes."""
    csz = max(64, min(512, int(out_size)))
    tris_raw = mesh.get("triangles") or []
    verts_raw = mesh.get("vertices") or []
    if exclude_bones and tris_raw:
        mesh_bids = list(mesh.get("bone_ids") or [])
        mesh_w = list(mesh.get("weights") or [])
        excl = {str(b) for b in exclude_bones if str(b)}
        excl_idxs = {idx for idx, bid in enumerate(mesh_bids) if bid in excl}
        if excl_idxs and mesh_w:
            kept_tris: list[list[int]] = []
            for tri_item in tris_raw:
                totals: dict[int, float] = {}
                for vi in tri_item:
                    if 0 <= int(vi) < len(mesh_w):
                        for b_idx, w_val in mesh_w[int(vi)]:
                            bi = int(b_idx)
                            totals[bi] = totals.get(bi, 0.0) + float(w_val)
                dom_bi = max(totals, key=lambda bi: totals[bi]) if totals else -1
                if dom_bi not in excl_idxs:
                    kept_tris.append(tri_item)
            tris_raw = kept_tris
    if not tris_raw or not verts_raw:
        return Image.new("RGBA", (csz, csz), (0, 0, 0, 0))

    mw = int(mesh.get("width") or rgba_im.width or CANONICAL_WORK_SIZE)
    mh = int(mesh.get("height") or rgba_im.height or CANONICAL_WORK_SIZE)
    src_rgba = rgba_im.convert("RGBA")
    if src_rgba.size != (mw, mh):
        src_rgba = _premultiplied_resize(src_rgba, (mw, mh), pixel_crisp=pixel_crisp)
    src_u8 = np.asarray(src_rgba, dtype=np.float32) / 255.0
    src_a = src_u8[:, :, 3:4]
    src_premul = np.concatenate([src_u8[:, :, :3] * src_a, src_a], axis=2)

    uvs = np.asarray(mesh.get("uvs") or [], dtype=np.float32)
    src_xy = np.stack([uvs[:, 0] * max(1, mw - 1), uvs[:, 1] * max(1, mh - 1)], axis=1)

    def_verts, dom_z = _compute_deformed_vertices(mesh, pose, out_size=csz, flip_w=flip_w)
    tris = np.asarray(tris_raw, dtype=np.int32)
    tri_z_verts = dom_z[tris]
    tri_z = np.mean(tri_z_verts, axis=1)
    tri_z_min = np.min(tri_z_verts, axis=1)
    sort_order = np.argsort(tri_z, kind="stable")

    out_premul = np.zeros((csz, csz, 4), dtype=np.float32)
    out_z = np.full((csz, csz), -9999.0, dtype=np.float32)

    for t_idx in sort_order:
        i0, i1, i2 = int(tris[t_idx, 0]), int(tris[t_idx, 1]), int(tris[t_idx, 2])
        x0, y0 = float(def_verts[i0, 0]), float(def_verts[i0, 1])
        x1, y1 = float(def_verts[i1, 0]), float(def_verts[i1, 1])
        x2, y2 = float(def_verts[i2, 0]), float(def_verts[i2, 1])

        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-4:
            continue

        bx0 = max(0, int(math.floor(min(x0, x1, x2))))
        by0 = max(0, int(math.floor(min(y0, y1, y2))))
        bx1 = min(csz - 1, int(math.ceil(max(x0, x1, x2))))
        by1 = min(csz - 1, int(math.ceil(max(y0, y1, y2))))
        if bx1 < bx0 or by1 < by0:
            continue

        xs = np.arange(bx0, bx1 + 1, dtype=np.float32) + 0.5
        ys = np.arange(by0, by1 + 1, dtype=np.float32) + 0.5
        gx, gy = np.meshgrid(xs, ys)

        inv_d = 1.0 / denom
        l0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) * inv_d
        l1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) * inv_d
        l2 = 1.0 - l0 - l1

        eps = -0.0025
        inside = (l0 >= eps) & (l1 >= eps) & (l2 >= eps)
        if not np.any(inside):
            continue

        # Clamp slight negative epsilon to avoid sampling out-of-triangle texels
        l0_c = np.maximum(l0[inside], 0.0)
        l1_c = np.maximum(l1[inside], 0.0)
        l2_c = np.maximum(l2[inside], 0.0)
        lsum = np.maximum(l0_c + l1_c + l2_c, 1e-6)
        l0_c /= lsum
        l1_c /= lsum
        l2_c /= lsum

        sx = l0_c * src_xy[i0, 0] + l1_c * src_xy[i1, 0] + l2_c * src_xy[i2, 0]
        sy = l0_c * src_xy[i0, 1] + l1_c * src_xy[i1, 1] + l2_c * src_xy[i2, 1]

        if pixel_crisp:
            ix = np.clip(np.round(sx).astype(np.int32), 0, mw - 1)
            iy = np.clip(np.round(sy).astype(np.int32), 0, mh - 1)
            sampled = src_premul[iy, ix]
        else:
            sx_c = np.clip(sx, 0.0, float(mw - 1))
            sy_c = np.clip(sy, 0.0, float(mh - 1))
            x_fl = np.floor(sx_c).astype(np.int32)
            y_fl = np.floor(sy_c).astype(np.int32)
            x_ce = np.minimum(x_fl + 1, mw - 1)
            y_ce = np.minimum(y_fl + 1, mh - 1)
            fx = (sx_c - x_fl)[:, None]
            fy = (sy_c - y_fl)[:, None]
            c00 = src_premul[y_fl, x_fl]
            c10 = src_premul[y_fl, x_ce]
            c01 = src_premul[y_ce, x_fl]
            c11 = src_premul[y_ce, x_ce]
            sampled = (
                c00 * (1.0 - fx) * (1.0 - fy)
                + c10 * fx * (1.0 - fy)
                + c01 * (1.0 - fx) * fy
                + c11 * fx * fy
            )

        sub_out = out_premul[by0:by1 + 1, bx0:bx1 + 1]
        sub_z = out_z[by0:by1 + 1, bx0:bx1 + 1]
        dst_px = sub_out[inside]
        dst_z_px = sub_z[inside]
        cur_tz = float(tri_z[t_idx])
        cur_tz_min = float(tri_z_min[t_idx])

        # Same z-layer or shared-joint bridge triangles: pick stronger alpha sample without double-darkening edges.
        # Higher z-layer (overlapping distinct limb): alpha-over composite onto lower layer.
        over_mask = (dst_px[:, 3] > 0.02) & ((cur_tz_min - dst_z_px) > 1.5)
        assign_mask = (~over_mask) & (sampled[:, 3] >= dst_px[:, 3])

        blended = sampled.copy()
        if np.any(over_mask):
            s_over = sampled[over_mask]
            d_over = dst_px[over_mask]
            inv_sa = 1.0 - s_over[:, 3:4]
            blended[over_mask] = s_over + d_over * inv_sa

        replace_mask = over_mask | assign_mask
        if np.any(replace_mask):
            updated = dst_px.copy()
            updated[replace_mask] = blended[replace_mask]
            sub_out[inside] = updated

            new_z = dst_z_px.copy()
            # Only stamp Z on non-trivial coverage so empty pixels stay background
            cov_ok = replace_mask & (blended[:, 3] > 0.15)
            new_z[cov_ok] = np.maximum(new_z[cov_ok], cur_tz)
            sub_z[inside] = new_z

    out_a = out_premul[:, :, 3]
    out_rgb = np.zeros_like(out_premul[:, :, :3])
    nz = out_a > (1.0 / 255.0)
    out_rgb[nz] = np.clip(out_premul[nz, :3] / out_a[nz, None], 0.0, 1.0)
    out_u8 = np.zeros((csz, csz, 4), dtype=np.uint8)
    out_u8[:, :, :3] = (out_rgb * 255.0).round().astype(np.uint8)
    out_u8[:, :, 3] = np.clip(out_a * 255.0, 0.0, 255.0).round().astype(np.uint8)
    out_u8[out_u8[:, :, 3] == 0, :3] = 0
    return Image.fromarray(out_u8, "RGBA")
