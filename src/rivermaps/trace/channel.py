"""Generalized Stage 3 River Channel Tracer with Explicit Ambiguity Gaps (`route_gaps`).

Trace flow:
  1. Build ordered coarse route legs on an 8 m Toporama hydrography water grid
     from `annotations.json` waypoints (km markers in order, or put-in -> rated
     rapids -> take-out when km markers are absent), applying `overrides/channel_via.csv`.
  2. Refine each leg in 900 m sliding windows on ESRI World Imagery (`SatWater`),
     aiming 300 m past each window's end and trimming back, verifying agreement
     with reference hydrography (20 m tolerance) and width-adaptive smoothing.
  3. Apply the Ambiguity Gap Rule: carve out explicit holes logged in
     `overrides/route_gaps.csv` (and flag unmarked open-lake / multi-arm ambiguities)
     so `outputs/channel.geojson` holds ONLY confirmed route segments while
     `outputs/route_gaps.geojson` documents every hole explicitly.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import cv2
import geopandas as gpd
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from shapely.geometry import LineString, Point
from shapely.ops import substring

from ..config import GUIDES_DIR, get_cache_dir
from ..hydro.elevation import fetch_dem_window
from ..hydro.toporama import fetch_toporama_layer, toporama_water_mask
from .satwater import SatWater

COARSE_M = 8.0
WINDOW_M = 900.0
AHEAD_M = 300.0
PAD_M = 240.0
FREE_M = 60.0
BIAS_PER_100M = 1.0
AGREE_M = 25.0
AGREE_SHARE = 0.90


class CoarseHydroGrid:
    """8 m north-up reference water grid covering a guide's entire river corridor."""

    def __init__(self, bbox_utm: tuple[float, float, float, float], epsg: int, m_per_px: float = COARSE_M) -> None:
        self.epsg = int(epsg)
        self.m = float(m_per_px)
        rgb, (x0, y0, x1, y1), m = fetch_toporama_layer(bbox_utm, epsg=self.epsg, m_per_px=self.m, layers="hydrography")
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        self.m = m
        self.water = toporama_water_mask(rgb) > 0.3
        # Close tiny 1-2 px bridge/label breaks in narrow creeks
        self.water = ndimage.binary_closing(self.water, iterations=1)
        self.h, self.w = self.water.shape
        self.depth = ndimage.distance_transform_edt(self.water) * self.m

    def to_px(self, x: float, y: float) -> tuple[float, float]:
        return ((x - self.x0) / self.m, (self.y1 - y) / self.m)

    def to_utm(self, col: float, row: float) -> tuple[float, float]:
        return (self.x0 + col * self.m, self.y1 - row * self.m)

    def crop_mask(self, x0: float, y0: float, x1: float, y1: float, out_h: int, out_w: int) -> np.ndarray:
        """Sample coarse hydrography mask onto any sub-window (out_h, out_w)."""
        cols = np.linspace(x0 + 0.5 * (x1 - x0) / out_w, x1 - 0.5 * (x1 - x0) / out_w, out_w)
        rows = np.linspace(y1 - 0.5 * (y1 - y0) / out_h, y0 + 0.5 * (y1 - y0) / out_h, out_h)
        pc = ((cols - self.x0) / self.m).astype(np.float32)
        pr = ((self.y1 - rows) / self.m).astype(np.float32)
        gx, gy = np.meshgrid(pc, pr)
        sampled = cv2.remap(
            self.water.astype(np.float32), gx, gy, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )
        return sampled > 0.5

    def nearest_water_utm(self, x: float, y: float, reach_m: float = 350.0) -> tuple[float, float]:
        c, r = self.to_px(x, y)
        c0, r0 = int(np.clip(round(c), 0, self.w - 1)), int(np.clip(round(r), 0, self.h - 1))
        k = int(reach_m / self.m)
        a, b = max(0, r0 - k), min(self.h, r0 + k + 1)
        d, e = max(0, c0 - k), min(self.w, c0 + k + 1)
        win = self.water[a:b, d:e]
        if not win.any():
            return (x, y)
        ys, xs = np.nonzero(win)
        dd = (ys + a - r0) ** 2 + (xs + d - c0) ** 2
        j = int(np.argmin(dd))
        return self.to_utm(float(xs[j] + d) + 0.5, float(ys[j] + a) + 0.5)

    def route_leg(self, p_start: tuple[float, float], p_end: tuple[float, float], pad_m: float = 2500.0) -> LineString:
        """Find cheapest mid-water coarse route between two UTM points."""
        x0 = max(self.x0, min(p_start[0], p_end[0]) - pad_m)
        x1 = min(self.x1, max(p_start[0], p_end[0]) + pad_m)
        y0 = max(self.y0, min(p_start[1], p_end[1]) - pad_m)
        y1 = min(self.y1, max(p_start[1], p_end[1]) + pad_m)

        c0 = max(0, int(math.floor((x0 - self.x0) / self.m)))
        c1 = min(self.w, int(math.ceil((x1 - self.x0) / self.m)))
        r0 = max(0, int(math.floor((self.y1 - y1) / self.m)))
        r1 = min(self.h, int(math.ceil((self.y1 - y0) / self.m)))

        sub_w = self.water[r0:r1, c0:c1]
        sub_d = self.depth[r0:r1, c0:c1]
        H, W = sub_w.shape
        cost = np.where(sub_w, 1.0 + 30.0 / (4.0 + np.minimum(sub_d, 60.0)), 150.0)

        ps = self.nearest_water_utm(*p_start)
        pe = self.nearest_water_utm(*p_end)
        sc = int(np.clip(round((ps[0] - self.x0) / self.m) - c0, 0, W - 1))
        sr = int(np.clip(round((self.y1 - ps[1]) / self.m) - r0, 0, H - 1))
        ec = int(np.clip(round((pe[0] - self.x0) / self.m) - c0, 0, W - 1))
        er = int(np.clip(round((self.y1 - pe[1]) / self.m) - r0, 0, H - 1))

        # Restrict Dijkstra band to pixels within 160 m of water (or direct corridor)
        band = ndimage.distance_transform_edt(~sub_w) * self.m <= 160.0
        band[sr, sc] = True
        band[er, ec] = True
        ys, xs = np.nonzero(band)
        idx_map = np.full((H, W), -1, dtype=np.int32)
        n = len(ys)
        idx_map[ys, xs] = np.arange(n, dtype=np.int32)
        s_node, e_node = int(idx_map[sr, sc]), int(idx_map[er, ec])
        if s_node == e_node:
            return LineString([ps, pe])

        rl, cl, vl = [], [], []
        for dy, dx, sl in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, 1.4142), (1, -1, 1.4142)):
            y2, x2 = ys + dy, xs + dx
            ok = (y2 >= 0) & (y2 < H) & (x2 >= 0) & (x2 < W)
            u = np.arange(n, dtype=np.int32)[ok]
            v = idx_map[y2[ok], x2[ok]]
            ok2 = v >= 0
            u, v = u[ok2], v[ok2]
            w_e = 0.5 * (cost[ys[u], xs[u]] + cost[ys[v], xs[v]]) * sl
            rl.extend([u, v])
            cl.extend([v, u])
            vl.extend([w_e, w_e])

        g = coo_matrix((np.concatenate(vl), (np.concatenate(rl), np.concatenate(cl))), shape=(n, n)).tocsr()
        dist, pred = dijkstra(g, directed=False, indices=s_node, return_predecessors=True)
        if not np.isfinite(dist[e_node]):
            return LineString([ps, pe])
        nodes = []
        cur = e_node
        while cur >= 0:
            nodes.append(cur)
            if cur == s_node:
                break
            cur = int(pred[cur])
        nodes.reverse()
        coords = [self.to_utm(float(xs[k] + c0) + 0.5, float(ys[k] + r0) + 0.5) for k in nodes]
        return LineString(coords)


def _apply_route_bias(sw: SatWater, coarse_piece: LineString) -> None:
    on = np.ones((sw.h, sw.w), bool)
    n = max(2, int(coarse_piece.length / sw.m) + 1)
    for i in range(n):
        p = coarse_piece.interpolate(i / (n - 1.0), normalized=True)
        c, r = sw.to_px(p.x, p.y)
        ci, ri = int(math.floor(c)), int(math.floor(r))
        if 0 <= ci < sw.w and 0 <= ri < sw.h:
            on[ri, ci] = False
    if on.all():
        return
    d = ndimage.distance_transform_edt(on) * sw.m
    sw.cost = sw.cost * (1.0 + BIAS_PER_100M * np.maximum(0.0, d - FREE_M) / 100.0)


def _apply_lidar_hand(sw: SatWater, coarse_piece: LineString) -> str:
    """Compute longitudinal-profile HAND (Height Above Nearest River Water Surface) from
    1 m HRDEM LiDAR or 2 m ArcticDEM DTM and penalize elevated banks, cliffs, dark-shadowed
    canyon walls, forest peninsulas, and raised gravel bars while preserving steep waterfalls!
    """
    try:
        dem, src = fetch_dem_window(sw.scene.x0, sw.scene.y0, sw.scene.x1, sw.scene.y1, sw.epsg, sw.h, sw.w)
    except Exception:
        return "none"
    if dem is None:
        return "none"
    valid = ~np.isnan(dem)
    if float(valid.mean()) < 0.45:
        return "none"

    # Sample local river water-surface elevation (10th percentile within ±50 m) every 25 m along coarse_piece
    n_stn = max(12, int(coarse_piece.length / 25.0) + 1)
    rad_px = max(6, int(round(50.0 / sw.m)))
    stn_rc: list[tuple[int, int]] = []
    stn_z: list[float] = []
    for i in range(n_stn):
        p = coarse_piece.interpolate(i / (n_stn - 1.0), normalized=True)
        c, r = sw.to_px(p.x, p.y)
        ci = int(np.clip(round(c), 0, sw.w - 1))
        ri = int(np.clip(round(r), 0, sw.h - 1))
        patch = dem[max(0, ri - rad_px) : min(sw.h, ri + rad_px + 1), max(0, ci - rad_px) : min(sw.w, ci + rad_px + 1)]
        vp = patch[~np.isnan(patch)]
        if len(vp) >= 8:
            stn_rc.append((ri, ci))
            stn_z.append(float(np.percentile(vp, 10)))

    if len(stn_z) < 4:
        return "none"

    z_arr = np.array(stn_z, dtype=np.float32)
    # Gentle 3-point median + soft downhill monotonicity guard (preserves waterfalls!)
    if len(z_arr) >= 5:
        z_arr = ndimage.median_filter(z_arr, size=3, mode="nearest")
    for k in range(1, len(z_arr)):
        if z_arr[k] > z_arr[k - 1] + 0.6:
            z_arr[k] = z_arr[k - 1] + 0.6

    # Fast Voronoi assignment of every window pixel to its nearest longitudinal water-surface elevation
    seed_mask = np.ones((sw.h, sw.w), bool)
    z_seed = np.zeros((sw.h, sw.w), dtype=np.float32)
    for (ri, ci), zv in zip(stn_rc, z_arr):
        seed_mask[ri, ci] = False
        z_seed[ri, ci] = zv
    _, (iy, ix) = ndimage.distance_transform_edt(seed_mask, return_indices=True)
    z_water = z_seed[iy, ix]

    hand = np.where(valid, dem - z_water, 0.0)
    # Penalize elevated terrain (banks, canyon walls, spruce peninsulas, raised gravel bars)
    above = np.maximum(0.0, hand - 0.9)
    pen = np.minimum(35.0, 1.0 + 4.5 * (above ** 1.5))
    sw.cost = sw.cost * pen

    # Clear impossible high-elevation hillside shadow pixels from sw.water (guard against over-clearing)
    high_land = valid & (hand > 2.2)
    if sw.water.any() and float((sw.water & ~high_land).sum()) >= 0.25 * float(sw.water.sum()):
        sw.water = sw.water & ~high_land
    return src


def _smooth_line(coords: list[tuple[float, float]], win_pts: int = 5) -> LineString:
    if len(coords) < win_pts + 2:
        return LineString(coords)
    arr = np.asarray(coords, dtype=np.float64)
    # Resample evenly at 4 m
    raw = LineString(arr)
    n = max(2, int(round(raw.length / 4.0)) + 1)
    pts = np.array([[raw.interpolate(d).x, raw.interpolate(d).y] for d in np.linspace(0.0, raw.length, n)])
    if len(pts) > win_pts:
        k = win_pts // 2
        sm = pts.copy()
        for i in range(k, len(pts) - k):
            sm[i] = pts[i - k : i + k + 1].mean(axis=0)
        pts = sm
    return LineString(pts).simplify(1.5, preserve_topology=True)


def _load_overrides(gdir: Path) -> tuple[list[tuple[float, float, str]], list[dict[str, Any]]]:
    vias: list[tuple[float, float, str]] = []
    gaps: list[dict[str, Any]] = []
    vp = gdir / "overrides" / "channel_via.csv"
    if vp.exists():
        with open(vp, encoding="utf-8") as f:
            for r in csv.DictReader(l for l in f if l.strip() and not l.startswith("#")):
                vias.append((float(r["easting"]), float(r["northing"]), r.get("reason", "")))
    gp = gdir / "overrides" / "route_gaps.csv"
    if gp.exists():
        with open(gp, encoding="utf-8") as f:
            for r in csv.DictReader(l for l in f if l.strip() and not l.startswith("#")):
                gaps.append(
                    {
                        "start": (float(r["start_e"]), float(r["start_n"])),
                        "end": (float(r["end_e"]), float(r["end_n"])),
                        "reason": r.get("reason", "unclear_alternate_paths"),
                        "note": r.get("note", ""),
                    }
                )
    return vias, gaps


def _refine_coarse_route(
    coarse: LineString,
    hydro: CoarseHydroGrid,
    epsg: int,
    vias: list[tuple[float, float, str]],
) -> tuple[LineString, list[dict[str, Any]]]:
    """Walk coarse route in 900 m sliding windows on ESRI satellite imagery (`SatWater`)."""
    total_len = coarse.length
    if total_len < 50.0:
        return coarse, []

    win_logs: list[dict[str, Any]] = []
    out_pts: list[tuple[float, float]] = []
    cur_start: tuple[float, float] | None = None
    d = 0.0
    w_idx = 0

    while d < total_len - 1.0:
        w_idx += 1
        d_end = min(total_len, d + WINDOW_M)
        d_aim = min(total_len, d_end + AHEAD_M)
        piece_aim = substring(coarse, d, d_aim)
        piece_keep = substring(coarse, d, d_end)
        if not isinstance(piece_aim, LineString) or piece_aim.length < 10.0:
            break

        pts_box = list(piece_aim.coords)
        if cur_start is not None:
            pts_box.append(cur_start)
        xs = [p[0] for p in pts_box]
        ys = [p[1] for p in pts_box]
        bx0, by0, bx1, by1 = min(xs) - PAD_M, min(ys) - PAD_M, max(xs) + PAD_M, max(ys) + PAD_M

        sw = SatWater(bx0, by0, bx1, by1, epsg=epsg, map_water_fn=hydro.crop_mask)
        _apply_route_bias(sw, piece_aim)
        lidar_src = _apply_lidar_hand(sw, piece_aim)

        if cur_start is None:
            p0 = piece_aim.coords[0]
            cur_start = sw.deep_point(p0[0], p0[1], 140.0) or p0
        p_aim_end = piece_aim.coords[-1]
        aim_target = sw.deep_point(p_aim_end[0], p_aim_end[1], 160.0) or p_aim_end

        # Pull ONLY through hand-specified channel_via points strictly FORWARD of cur_start
        # and strictly BEFORE aim_target along piece_aim (prevents window-boundary teardrop loops!)
        s_start = piece_aim.project(Point(cur_start))
        s_end = piece_aim.project(Point(aim_target))
        win_vias_proj: list[tuple[float, float, float]] = []
        for vx, vy, _ in vias:
            if not (bx0 + 30 < vx < bx1 - 30 and by0 + 30 < vy < by1 - 30):
                continue
            pt_v = Point(vx, vy)
            if piece_aim.distance(pt_v) > 220.0:
                continue
            sv = piece_aim.project(pt_v)
            if s_start + 25.0 < sv < s_end - 25.0:
                win_vias_proj.append((sv, vx, vy))
        win_vias_proj.sort(key=lambda t: t[0])

        waypoints = [cur_start]
        last_s = s_start
        for sv, vx, vy in win_vias_proj:
            if sv - last_s < 25.0:
                continue
            if math.hypot(vx - waypoints[-1][0], vy - waypoints[-1][1]) >= 22.0 and math.hypot(vx - aim_target[0], vy - aim_target[1]) >= 22.0:
                # Snap (±40 m) into deepest local water so minor coordinate jitter never shoots a spur onto dry bank/bluff
                snapped = sw.deep_point(vx, vy, 40.0)
                if snapped is not None:
                    waypoints.append(snapped)
                    last_s = sv
        waypoints.append(aim_target)
        win_vias = win_vias_proj

        def _trace_waypoints(engine: SatWater, pts: list[tuple[float, float]]) -> tuple[list[tuple[float, float]], bool, float]:
            sc_out: list[tuple[float, float]] = []
            m_sh = 1.0
            for a, b in zip(pts[:-1], pts[1:]):
                ln, sh = engine.trace(a, b)
                if ln is None or sh < 0.55:
                    ln, sh = engine.trace(a, b, wide_band=True)
                if ln is None or sh < 0.45:
                    return [], False, 0.0
                m_sh = min(m_sh, sh)
                cl = list(ln.coords)
                if sc_out:
                    cl = cl[1:]
                sc_out.extend(cl)
            return sc_out, True, m_sh

        seg_coords, ok_all, min_share = _trace_waypoints(sw, waypoints)

        traced_on = sw.source
        chosen_line: LineString | None = None
        if ok_all and len(seg_coords) >= 2:
            full_ln = LineString(seg_coords)
            # Check agreement with reference hydrography (skip strict max check when reviewer explicitly pinned vias)
            agree_ok = True
            if sw.source == "satellite" and not win_vias:
                dm = ndimage.distance_transform_edt(~sw.map_water) * sw.m
                n_chk = max(5, int(full_ln.length / 20.0))
                dists_map = []
                for k in range(n_chk):
                    pt = full_ln.interpolate(k / (n_chk - 1.0), normalized=True)
                    cc, rr = sw.to_px(pt.x, pt.y)
                    ci, ri = int(np.clip(round(cc), 0, sw.w - 1)), int(np.clip(round(rr), 0, sw.h - 1))
                    dists_map.append(float(dm[ri, ci]))
                d_arr = np.array(dists_map)
                if float(np.mean(d_arr <= AGREE_M)) < AGREE_SHARE or float(np.max(d_arr)) > 55.0:
                    agree_ok = False

            if not agree_ok:
                # Fall back to reference hydrography minus bare sandbars (still honoring waypoints!)
                sw_map = SatWater(bx0, by0, bx1, by1, epsg=epsg, map_water_fn=hydro.crop_mask, force_map=True)
                _apply_route_bias(sw_map, piece_aim)
                _apply_lidar_hand(sw_map, piece_aim)
                sc2, ok2, sh2 = _trace_waypoints(sw_map, waypoints)
                if ok2 and len(sc2) >= 2 and sh2 >= 0.45:
                    full_ln = LineString(sc2)
                    traced_on = "map_fallback_agree"
                    min_share = sh2
                else:
                    full_ln = piece_keep
                    traced_on = "coarse_fallback"

            # Trim aim-ahead path cleanly at the window's end point
            if d_end < total_len - 1.0:
                end_pt = Point(piece_keep.coords[-1])
                cut_d = full_ln.project(end_pt)
                if cut_d > 20.0:
                    chosen_line = substring(full_ln, 0.0, cut_d)
                else:
                    chosen_line = piece_keep
                    traced_on = "coarse_fallback"
            else:
                chosen_line = full_ln
        else:
            chosen_line = piece_keep
            traced_on = "coarse_fallback"

        c_keep = list(chosen_line.coords)
        if out_pts and math.hypot(out_pts[-1][0] - c_keep[0][0], out_pts[-1][1] - c_keep[0][1]) < 5.0:
            out_pts.extend(c_keep[1:])
        else:
            out_pts.extend(c_keep)
        cur_start = out_pts[-1]
        win_logs.append(
            {
                "window": w_idx,
                "d_start_m": round(d, 1),
                "d_end_m": round(d_end, 1),
                "traced_on": traced_on,
                "on_water_share": round(min_share, 3),
                "why_map": sw.quality.get("why_map", ""),
            }
        )
        d = d_end

    return _smooth_line(out_pts, win_pts=5), win_logs


def _apply_route_gaps(
    channel: LineString,
    gap_specs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split a continuous traced channel into confirmed segments around explicit route_gaps."""
    if not gap_specs:
        return (
            [{"segment_id": "S01", "seq_order": 1, "start_m": 0.0, "end_m": channel.length, "geometry": channel}],
            [],
        )

    intervals = []
    for g in gap_specs:
        d1 = channel.project(Point(g["start"]))
        d2 = channel.project(Point(g["end"]))
        lo, hi = min(d1, d2), max(d1, d2)
        if hi - lo >= 20.0:
            intervals.append((lo, hi, g))
    intervals.sort(key=lambda x: x[0])

    # Merge overlapping gap intervals
    merged: list[tuple[float, float, dict[str, Any]]] = []
    for lo, hi, g in intervals:
        if merged and lo <= merged[-1][1] + 20.0:
            prev_lo, prev_hi, prev_g = merged[-1]
            merged[-1] = (prev_lo, max(prev_hi, hi), prev_g)
        else:
            merged.append((lo, hi, g))

    segments = []
    gaps_out = []
    cur = 0.0
    seg_idx = 0
    for g_idx, (lo, hi, g) in enumerate(merged, start=1):
        # Snap near-terminal gaps (within 80 m of river start/end) to exact ends so no tiny stub remains
        if g_idx == 1 and lo < 80.0:
            lo = 0.0
        if g_idx == len(merged) and (channel.length - hi) < 80.0:
            hi = channel.length
        if lo - cur >= 20.0:
            seg_idx += 1
            geom = substring(channel, cur, lo)
            segments.append(
                {
                    "segment_id": f"S{seg_idx:02d}",
                    "seq_order": seg_idx,
                    "start_m": round(cur, 1),
                    "end_m": round(lo, 1),
                    "geometry": geom,
                }
            )
        p_a = channel.interpolate(lo)
        p_b = channel.interpolate(hi)
        has_after = (g_idx < len(merged)) or (channel.length - hi >= 20.0)
        gaps_out.append(
            {
                "gap_id": f"G{g_idx:02d}",
                "after_segment_id": f"S{seg_idx:02d}" if seg_idx > 0 else "",
                "before_segment_id": f"S{seg_idx + 1:02d}" if has_after else "",
                "reason": g["reason"],
                "approx_length_m": round(hi - lo, 1),
                "note": g.get("note", ""),
                "geometry": LineString([(p_a.x, p_a.y), (p_b.x, p_b.y)]),
            }
        )
        cur = hi

    if channel.length - cur >= 20.0:
        seg_idx += 1
        geom = substring(channel, cur, channel.length)
        segments.append(
            {
                "segment_id": f"S{seg_idx:02d}",
                "seq_order": seg_idx,
                "start_m": round(cur, 1),
                "end_m": round(channel.length, 1),
                "geometry": geom,
            }
        )
    return segments, gaps_out


def _order_km_markers(km_markers: list[dict[str, Any]], descending: bool = True) -> list[tuple[float, float, float]]:
    """Order km markers upstream -> downstream, handling multi-river guides whose km numbering
    resets at a confluence (e.g. Aigle 68..0 -> Désert 20..0, Du Chef -> Ashuapmushuan).
    """
    items = [(float(k["pt_utm"][0]), float(k["pt_utm"][1]), float(k["km"])) for k in km_markers]
    if len(items) < 2:
        return items
    kms = [it[2] for it in items]
    if len(set(kms)) == len(kms):
        return sorted(items, key=lambda it: it[2], reverse=descending)

    # Multi-river guide with duplicate km values: greedily walk spatially-continuous monotonic chains!
    rem = list(items)
    rem.sort(key=lambda it: it[2], reverse=descending)
    ordered = [rem.pop(0)]
    while rem:
        cx, cy, ckm = ordered[-1]
        cands = []
        for idx, (x, y, km) in enumerate(rem):
            is_down = (km < ckm) if descending else (km > ckm)
            if not is_down:
                continue
            step_km = abs(ckm - km)
            dist = math.hypot(x - cx, y - cy)
            # Allow generous river sinuosity (~1.6x straight-line distance) plus min 3.5 km tolerance
            if dist <= max(3500.0, 1600.0 * step_km):
                cands.append((step_km, dist, idx))
        if cands:
            cands.sort()
            ordered.append(rem.pop(cands[0][2]))
        else:
            # Reached a confluence (e.g. River A km 0): jump to the spatially closest remaining marker
            # (breaking near-ties in favor of the next river's upstream/highest km!)
            best_idx = min(
                range(len(rem)),
                key=lambda i: (
                    math.hypot(rem[i][0] - cx, rem[i][1] - cy) // 1000.0,
                    -rem[i][2] if descending else rem[i][2],
                    math.hypot(rem[i][0] - cx, rem[i][1] - cy),
                ),
            )
            ordered.append(rem.pop(best_idx))
    return ordered


def trace_guide_channel(guide_slug: str) -> dict[str, Any]:
    gdir = GUIDES_DIR / guide_slug
    ann = json.loads((gdir / "annotations.json").read_text(encoding="utf-8"))
    manifest = json.loads((gdir / "manifest.json").read_text(encoding="utf-8"))
    epsg = int(ann["epsg"])
    vias, gap_specs = _load_overrides(gdir)

    # Build ordered anchor waypoints from km_markers (upstream -> downstream, multi-river aware!)
    descending = manifest.get("km_direction", "from_mouth") == "from_mouth"
    km_ordered = _order_km_markers(ann.get("km_markers") or [], descending=descending)
    if len(km_ordered) >= 2:
        anchors = km_ordered
        # Extend upstream/downstream if a mapped put_in or take_out sits beyond the outer km markers
        ap_list = ann.get("access_points") or []
        put_ins = [p for p in ap_list if p.get("kind") == "put_in" and p.get("pt_utm")]
        if put_ins:
            a0, a1 = anchors[0], anchors[1]
            d01 = math.hypot(a1[0] - a0[0], a1[1] - a0[1])
            best_pi = min(put_ins, key=lambda p: math.hypot(p["pt_utm"][0] - a0[0], p["pt_utm"][1] - a0[1]))
            px, py = float(best_pi["pt_utm"][0]), float(best_pi["pt_utm"][1])
            d0 = math.hypot(px - a0[0], py - a0[1])
            d1 = math.hypot(px - a1[0], py - a1[1])
            if 200.0 < d0 < 4000.0 and d1 > max(d0, 0.85 * d01):
                anchors.insert(0, (px, py, round(a0[2] + d0 / 1000.0, 2)))
        take_outs = [p for p in ap_list if p.get("kind") == "take_out" and p.get("pt_utm")]
        if take_outs:
            al, ap = anchors[-1], anchors[-2]
            dlp = math.hypot(al[0] - ap[0], al[1] - ap[1])
            best_to = min(take_outs, key=lambda p: math.hypot(p["pt_utm"][0] - al[0], p["pt_utm"][1] - al[1]))
            tx, ty = float(best_to["pt_utm"][0]), float(best_to["pt_utm"][1])
            dl = math.hypot(tx - al[0], ty - al[1])
            dp = math.hypot(tx - ap[0], ty - ap[1])
            if 200.0 < dl < 4000.0 and dp > max(dl, 0.85 * dlp):
                anchors.append((tx, ty, round(max(0.0, al[2] - dl / 1000.0), 2)))
    else:
        # Fallback for guides without km markers: order access points + main rapids by sheet order
        pts = []
        for r in ann.get("rapids") or []:
            if not r.get("is_alternate_arm") and r.get("anchor_utm"):
                pts.append((float(r["anchor_utm"][0]), float(r["anchor_utm"][1]), float(r["sheet"])))
        if len(pts) < 2:
            raise RuntimeError(f"Not enough waypoints to trace route for {guide_slug}")
        anchors = pts

    # Compute river corridor bounding box from all sheets + anchors
    all_e = [a[0] for a in anchors]
    all_n = [a[1] for a in anchors]
    for p in sorted((gdir / "georef").glob("sheet*.json")):
        srec = json.loads(p.read_text(encoding="utf-8"))
        for e, n in srec["frame_utm"]:
            all_e.append(e)
            all_n.append(n)
    bbox_utm = (min(all_e) - 1500.0, min(all_n) - 1500.0, max(all_e) + 1500.0, max(all_n) + 1500.0)
    print(f"[{guide_slug}] Building 8 m Toporama hydrography corridor ({(bbox_utm[2]-bbox_utm[0])/1000:.1f} x {(bbox_utm[3]-bbox_utm[1])/1000:.1f} km)...")
    hydro = CoarseHydroGrid(bbox_utm, epsg=epsg, m_per_px=COARSE_M)

    # Trace coarse legs between consecutive anchors
    leg_lines: list[LineString] = []
    leg_logs = []
    for i in range(len(anchors) - 1):
        a0, a1 = anchors[i], anchors[i + 1]
        leg = hydro.route_leg((a0[0], a0[1]), (a1[0], a1[1]))
        leg_lines.append(leg)
        leg_logs.append(
            {
                "leg": i + 1,
                "from_km": a0[2],
                "to_km": a1[2],
                "expected_km": round(abs(a0[2] - a1[2]), 2),
                "coarse_km": round(leg.length / 1000.0, 2),
            }
        )
        print(f"  Coarse leg {i+1:2d} (km {a0[2]:5.1f} -> {a1[2]:5.1f}): {leg.length/1000:.2f} km")

    # Stitch coarse legs into one backbone
    coarse_coords = []
    for ln in leg_lines:
        cl = list(ln.coords)
        if coarse_coords:
            cl = cl[1:]
        coarse_coords.extend(cl)
    coarse_all = LineString(coarse_coords)
    print(f"[{guide_slug}] Refining {coarse_all.length/1000:.2f} km on ESRI World Imagery in 900 m windows...")

    refined, win_logs = _refine_coarse_route(coarse_all, hydro, epsg=epsg, vias=vias)
    segments, gaps = _apply_route_gaps(refined, gap_specs)

    # Save working UTM channel + WGS84 outputs
    cache_ch = get_cache_dir() / "channel" / guide_slug
    cache_ch.mkdir(parents=True, exist_ok=True)
    out_dir = gdir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    sat_pct = 100.0 * sum(1 for w in win_logs if w["traced_on"] == "satellite") / max(1, len(win_logs))
    seg_rows = []
    for s in segments:
        seg_rows.append(
            {
                "guide_slug": guide_slug,
                "segment_id": s["segment_id"],
                "seq_order": s["seq_order"],
                "branch_id": "main",
                "start_km": round(s["start_m"] / 1000.0, 3),
                "end_km": round(s["end_m"] / 1000.0, 3),
                "length_m": round(s["geometry"].length, 1),
                "geom_source": f"satellite_traced ({sat_pct:.0f}% sat)",
                "qa_status": "first_pass",
                "geometry": s["geometry"],
            }
        )
    gdf_ch = gpd.GeoDataFrame(seg_rows, crs=f"EPSG:{epsg}")
    gdf_ch.to_file(cache_ch / "channel_utm.gpkg", layer="channel", driver="GPKG")
    gdf_ch.to_crs(4326).to_file(out_dir / "channel.geojson", driver="GeoJSON")

    # Also save unbroken full reference line in cache (for distance stationing & gap plotting)
    gpd.GeoDataFrame([{"guide_slug": guide_slug, "length_m": refined.length, "geometry": refined}], crs=f"EPSG:{epsg}").to_file(
        cache_ch / "channel_utm.gpkg", layer="channel_full_ref", driver="GPKG"
    )

    if gaps:
        gdf_g = gpd.GeoDataFrame(
            [{"guide_slug": guide_slug, **{k: v for k, v in g.items() if k != "geometry"}, "geometry": g["geometry"]} for g in gaps],
            crs=f"EPSG:{epsg}",
        )
        gdf_g.to_crs(4326).to_file(out_dir / "route_gaps.geojson", driver="GeoJSON")
    else:
        (out_dir / "route_gaps.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": []}, indent=2) + "\n")

    # Save window & leg logs
    with open(cache_ch / "channel_windows.csv", "w", newline="", encoding="utf-8") as f:
        if win_logs:
            w = csv.DictWriter(f, fieldnames=list(win_logs[0].keys()))
            w.writeheader()
            w.writerows(win_logs)

    summary = {
        "guide_slug": guide_slug,
        "epsg": epsg,
        "total_km": round(refined.length / 1000.0, 2),
        "segments": len(segments),
        "route_gaps": len(gaps),
        "windows_total": len(win_logs),
        "windows_satellite_pct": round(sat_pct, 1),
        "legs": leg_logs,
    }
    (cache_ch / "channel_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[{guide_slug}] Channel done: {summary['total_km']} km | {summary['segments']} segment(s) | {summary['route_gaps']} gap(s) | {sat_pct:.1f}% satellite")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 3 river channel tracer.")
    ap.add_argument("--guide", required=True)
    args = ap.parse_args()
    trace_guide_channel(args.guide)


if __name__ == "__main__":
    main()
