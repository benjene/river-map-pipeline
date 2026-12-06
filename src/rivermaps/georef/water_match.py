"""Automated integer-kilometre georeferencing by matching a gridded sheet's water
against reference Canada Toporama hydrography (solving cropped marginless topo
sheets + auto-detecting NAD83 vs NAD27!).

Mathematical intuition:
  Once `grid_detector.detect_grid()` locks a 1 km UTM grid lattice on a sheet,
  the image's exact scale, tilt, and sub-km phase are ALREADY known to ~0.3 px.
  The ONLY remaining unknowns are:
    1. Cardinal rotation rot in {0, 90, 180, 270} deg
    2. Datum in {'NAD83', 'NAD27'} (NAD27 shifts the 1 km grid by ~(+44 m E, +222 m N)!)
    3. Integer kilometre translation (E0_km, N0_km) inside the river's search box.

  Warping the sheet's water mask directly onto a north-up grid aligned to the
  lattice's 1 km phase (in both NAD83 and NAD27) lets FFT cross-correlation
  evaluate EVERY integer-kilometre shift in a 50 x 50 km search box in < 0.2 s!
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from pyproj import Transformer

from ..hydro.toporama import fetch_toporama_layer, toporama_water_mask
from .affine import aff_apply, epsg_for_utm, fit_affine_lsq, nts_to_bbox, utm_zone_for_lon
from .grid_detector import crossing_px


def extract_sheet_water_mask(rgb: np.ndarray) -> np.ndarray:
    """Extract water mask (lakes + rivers) from a colour topo scan, suppressing
    thin pale-blue grid lines while preserving lakes and river ribbons.
    """
    f = rgb.astype(np.float32)
    r, g, b = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    # On federal colour topo sheets (1:50k scans + Toporama), water has B > G and B > R
    # and is reasonably bright (not black text/symbols)
    lum = (r + g + b) / 3.0
    blue_over_r = b - r
    blue_over_g = b - g
    # Candidate blue pixels (lakes, rivers, and grid lines)
    raw = ((blue_over_r > 12.0) & (blue_over_g > 4.0) & (lum > 75.0)).astype(np.uint8)
    # Remove 1-2 px thin straight grid lines via slight morphological opening,
    # while keeping river ribbons (>= 3 px wide) and lakes; also keep strong river blues
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(raw, cv2.MORPH_OPEN, k_open)
    # Strong river blue lines (narrow streams on 1:50k topos are darker saturated blue than pale grid)
    strong_river = ((blue_over_r > 28.0) & (blue_over_g > 12.0) & (lum < 215.0) & (lum > 60.0)).astype(np.uint8)
    mask = np.maximum(opened, strong_river)
    return mask.astype(np.float32)


def _lattice_local_affine(grid: dict[str, Any], rot_deg: int, grid_spacing_m: float = 1000.0) -> list[float]:
    """Build affine mapping pixel (x, y) -> local UTM (E_rel, N_rel) anchored at
    lattice intersection (k_v=0, k_h=0) -> (0, 0), for cardinal rotation rot_deg
    (clockwise angle of Grid North from page-up: 0, 90, 180, 270).
    """
    W, H = grid["width"], grid["height"]
    pts_px, pts_rel = [], []
    # Orientation mapping (k_v increases left->right, k_h increases top->bottom):
    # rot=0   (N up):    E = +k_v, N = -k_h
    # rot=90  (N right): E = +k_h, N = +k_v
    # rot=180 (N down):  E = -k_v, N = +k_h
    # rot=270 (N left):  E = -k_h, N = -k_v
    for v in grid["v_lines"]:
        for h in grid["h_lines"]:
            if not (v["use"] and h["use"]):
                continue
            x, y = crossing_px(v, h, W, H)
            kv, kh = v["k"], h["k"]
            if rot_deg == 0:
                er, nr = kv, -kh
            elif rot_deg == 90:
                er, nr = kh, kv
            elif rot_deg == 180:
                er, nr = -kv, kh
            elif rot_deg == 270:
                er, nr = -kh, -kv
            else:
                raise ValueError(f"rot_deg must be 0/90/180/270, got {rot_deg}")
            pts_px.append((x, y))
            pts_rel.append((er * grid_spacing_m, nr * grid_spacing_m))
    aff, _ = fit_affine_lsq(np.array(pts_px), np.array(pts_rel))
    return aff


def _warp_mask_to_local_northup(
    mask: np.ndarray, local_aff: list[float], m_per_px: float
) -> tuple[np.ndarray, float, float]:
    """Warp sheet water mask onto a north-up grid with pixel size m_per_px where
    pixel (col, row) corresponds to local (E_rel, N_rel) = (e0 + col*m, n1 - row*m).
    Grid-snaps e0, n1 to integer multiples of m_per_px!
    Returns (warped_mask, e0, n1).
    """
    H, W = mask.shape[:2]
    corners = [aff_apply(local_aff, x, y) for x, y in ((0, 0), (W, 0), (W, H), (0, H))]
    e_min = math.floor(min(c[0] for c in corners) / m_per_px) * m_per_px
    e_max = math.ceil(max(c[0] for c in corners) / m_per_px) * m_per_px
    n_min = math.floor(min(c[1] for c in corners) / m_per_px) * m_per_px
    n_max = math.ceil(max(c[1] for c in corners) / m_per_px) * m_per_px
    out_w = int(round((e_max - e_min) / m_per_px))
    out_h = int(round((n_max - n_min) / m_per_px))

    # Map pixel (x, y) -> output (col, row):
    # col = (E_rel - e_min) / m = (a*x + c*y + e - e_min) / m
    # row = (n_max - N_rel) / m = (-b*x - d*y + n_max - f) / m
    a, b, c, d, e, f = local_aff
    M = np.array(
        [
            [a / m_per_px, c / m_per_px, (e - e_min) / m_per_px],
            [-b / m_per_px, -d / m_per_px, (n_max - f) / m_per_px],
        ],
        dtype=np.float32,
    )
    warped = cv2.warpAffine(mask, M, (out_w, out_h), flags=cv2.INTER_AREA, borderValue=0.0)
    return warped, float(e_min), float(n_max)


def match_gridded_sheet_to_water(
    rgb: np.ndarray,
    grid: dict[str, Any],
    search_bbox_lonlat: tuple[float, float, float, float],
    rotations: tuple[int, ...] = (0, 90, 180, 270),
    datums: tuple[str, ...] = ("NAD83", "NAD27"),
    grid_spacing_m: float = 1000.0,
    m_per_px: float = 20.0,
) -> dict[str, Any]:
    """Find the exact integer-km alignment, cardinal rotation, and datum (NAD83 vs NAD27)
    of a gridded colour topo sheet inside search_bbox_lonlat.
    """
    min_lon, min_lat, max_lon, max_lat = search_bbox_lonlat
    zone = utm_zone_for_lon(0.5 * (min_lon + max_lon))
    epsg_83 = epsg_for_utm(zone, "NAD83")
    tr_ll_83 = Transformer.from_crs(4326, epsg_83, always_xy=True)

    xs, ys = [], []
    for lon in (min_lon, max_lon):
        for lat in (min_lat, max_lat):
            x, y = tr_ll_83.transform(lon, lat)
            xs.append(x)
            ys.append(y)
    # Pad search bbox by 4 km on all sides
    pad = 4000.0
    bbox_utm = (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)

    # Fetch clean Toporama hydrography reference in NAD83 UTM
    ref_rgb, (rx0, ry0, rx1, ry1), m = fetch_toporama_layer(bbox_utm, epsg_83, m_per_px=m_per_px, layers="hydrography")
    ref_water = toporama_water_mask(ref_rgb)
    # Slight Gaussian blur (~2 px = 40 m) tolerates 1:50k generalization differences
    ref_s = cv2.GaussianBlur(ref_water, (0, 0), sigmaX=1.5)
    # Normalize zero-mean locally/globally for crisp NCC
    ref_s = ref_s - float(ref_s.mean())

    # Compute local NAD27 -> NAD83 shift vector at center of search bbox (using NTv2!)
    cx_83, cy_83 = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)
    tr_83_27 = Transformer.from_crs(epsg_83, epsg_for_utm(zone, "NAD27"), always_xy=True)
    tr_27_83 = Transformer.from_crs(epsg_for_utm(zone, "NAD27"), epsg_83, always_xy=True)
    cx_27, cy_27 = tr_83_27.transform(cx_83, cy_83)
    cx_back, cy_back = tr_27_83.transform(cx_27, cy_27)
    # A NAD27 integer km (E27, N27) sits in NAD83 at (E27 + dE_27to83, N27 + dN_27to83)
    dE_27to83 = cx_back - cx_27
    dN_27to83 = cy_back - cy_27

    sheet_water = extract_sheet_water_mask(rgb)
    candidates: list[dict[str, Any]] = []

    step_px = grid_spacing_m / m
    for rot in rotations:
        local_aff = _lattice_local_affine(grid, rot, grid_spacing_m=grid_spacing_m)
        tpl_raw, e0_loc, n1_loc = _warp_mask_to_local_northup(sheet_water, local_aff, m)
        th, tw = tpl_raw.shape
        if th >= ref_s.shape[0] or tw >= ref_s.shape[1]:
            continue
        tpl = cv2.GaussianBlur(tpl_raw, (0, 0), sigmaX=1.5)
        tpl = tpl - float(tpl.mean())
        tpl_norm = float(np.linalg.norm(tpl))
        if tpl_norm < 1e-3:
            continue

        # Fast normalized cross-correlation over entire reference window via OpenCV FFT
        ncc = cv2.matchTemplate(ref_s.astype(np.float32), tpl.astype(np.float32), cv2.TM_CCOEFF_NORMED)
        nh, nw = ncc.shape

        # Evaluate ONLY valid discrete integer-km grid alignments for each datum!
        for datum in datums:
            off_e = dE_27to83 if datum == "NAD27" else 0.0
            off_n = dN_27to83 if datum == "NAD27" else 0.0
            # Where (k_v=0, k_h=0) lands in NAD83 if it is integer km (E_k0, N_k0) in `datum`:
            # Template top-left pixel (col=0, row=0) has local (e0_loc, n1_loc), so in NAD83:
            #   top_left_E83 = E_k0 + off_e + e0_loc  -> ref col = (top_left_E83 - rx0) / m
            #   top_left_N83 = N_k0 + off_n + n1_loc  -> ref row = (ry1 - top_left_N83) / m
            e_km_min = int(math.ceil((rx0 - off_e - e0_loc) / grid_spacing_m))
            e_km_max = int(math.floor((rx0 + (nw - 1) * m - off_e - e0_loc) / grid_spacing_m))
            n_km_min = int(math.ceil((ry1 - (nh - 1) * m - off_n - n1_loc) / grid_spacing_m))
            n_km_max = int(math.floor((ry1 - off_n - n1_loc) / grid_spacing_m))

            best_score = -1.0
            second_score = -1.0
            best_hit = None
            for ek in range(e_km_min, e_km_max + 1):
                E_k0 = ek * grid_spacing_m
                col_f = (E_k0 + off_e + e0_loc - rx0) / m
                c0 = int(round(col_f))
                if not (1 <= c0 < nw - 1):
                    continue
                for nk in range(n_km_min, n_km_max + 1):
                    N_k0 = nk * grid_spacing_m
                    row_f = (ry1 - (N_k0 + off_n + n1_loc)) / m
                    r0 = int(round(row_f))
                    if not (1 <= r0 < nh - 1):
                        continue
                    # Allow tiny ±1 px (±20 m) local peak tolerance around exact integer-km cell
                    patch = ncc[r0 - 1 : r0 + 2, c0 - 1 : c0 + 2]
                    sc = float(patch.max())
                    if sc > best_score:
                        second_score = best_score
                        best_score = sc
                        pr, pc = np.unravel_index(int(patch.argmax()), patch.shape)
                        res_e = (c0 + (pc - 1) - col_f) * m
                        res_n = -(r0 + (pr - 1) - row_f) * m
                        best_hit = {
                            "score": round(sc, 4),
                            "rotation_deg": rot,
                            "datum": datum,
                            "utm_zone": zone,
                            "epsg_native": epsg_for_utm(zone, datum),
                            "epsg_nad83": epsg_83,
                            "origin_e_native": E_k0,
                            "origin_n_native": N_k0,
                            "water_residual_e_m": round(float(res_e), 1),
                            "water_residual_n_m": round(float(res_n), 1),
                        }
                    elif sc > second_score:
                        second_score = sc

            if best_hit is not None:
                best_hit["second_in_mode"] = round(second_score, 4)
                candidates.append(best_hit)

    candidates.sort(key=lambda c: c["score"], reverse=True)
    if not candidates:
        return {"ok": False, "reason": "no_candidates_fit_search_bbox"}

    top = candidates[0]
    runner_up = candidates[1]["score"] if len(candidates) > 1 else 0.0
    best_other_int = max(runner_up, top["second_in_mode"])
    margin = round(top["score"] - best_other_int, 4)

    # Build final exact pixel -> NAD83 UTM affine (via NTv2 if datum == NAD27!)
    W, H = grid["width"], grid["height"]
    pts_px, pts_83 = [], []
    tr = tr_27_83 if top["datum"] == "NAD27" else None
    rot = top["rotation_deg"]
    for v in grid["v_lines"]:
        for h in grid["h_lines"]:
            if not (v["use"] and h["use"]):
                continue
            x, y = crossing_px(v, h, W, H)
            kv, kh = v["k"], h["k"]
            if rot == 0:
                er, nr = kv, -kh
            elif rot == 90:
                er, nr = kh, kv
            elif rot == 180:
                er, nr = -kv, kh
            else:
                er, nr = -kh, -kv
            e_nat = top["origin_e_native"] + er * grid_spacing_m
            n_nat = top["origin_n_native"] + nr * grid_spacing_m
            if tr is not None:
                e83, n83 = tr.transform(e_nat, n_nat)
            else:
                e83, n83 = e_nat, n_nat
            pts_px.append((x, y))
            pts_83.append((e83, n83))

    px2utm83, fit_res = fit_affine_lsq(np.array(pts_px), np.array(pts_83))
    return {
        "ok": True,
        "best": top,
        "margin_over_second": margin,
        "top_5_candidates": candidates[:5],
        "px2utm_nad83": px2utm83,
        "fit_rms_m": round(float(np.sqrt(np.mean(fit_res ** 2))), 2),
        "fit_max_m": round(float(fit_res.max()), 2),
        "n_crossings": len(pts_px),
    }
