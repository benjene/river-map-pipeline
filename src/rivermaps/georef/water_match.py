"""Automated integer-kilometre georeferencing by matching a gridded sheet's water
(+ shoreline edges & contours) against 1:50k Canada Toporama hydrography.

Two-phase matching + post-warp 4-quadrant ground-truth verification:
  1. Coarse FFT/NCC shortlist across zones, rotations (0/90/180/270), and datums
     (NAD83 vs NAD27), fusing Canny shoreline edges on coastal/high-water sheets
     (eliminates blue-ocean vs white-Toporama-ocean polarity flips like Natashquan s28!).
  2. Mandatory Fine 1:50k Toporama lock (`m_per_px = 12.0`, strictly < 20 m/px so
     Toporama WMS NEVER silently switches to shifted 1:250k NTDB — fixes Du Chef s01-s04!).
  3. Post-warp unclamped (±140 m) 4-quadrant 1:50k Toporama alignment verification at
     `6.0 m/px`, with:
       - coherent sub-grid translation refinement for vintage NAD27 paper shifts (15-90 m),
       - automatic piecewise 2-half seam splitting for pasted multi-NTS scans (e.g. Aigle s01),
       - explicit `internal_map_seam` flagging when quadrant vectors diverge > 30 m.
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from pyproj import Transformer

from ..hydro.toporama import fetch_toporama_layer, toporama_water_mask
from .affine import aff_apply, epsg_for_utm, fit_affine_lsq, utm_zone_for_lon
from .grid_detector import crossing_px


def extract_sheet_water_mask(rgb: np.ndarray) -> np.ndarray:
    """Extract water mask (lakes + rivers) from a colour topo scan, suppressing
    thin pale-blue grid lines while preserving lakes and river ribbons.
    """
    f = rgb.astype(np.float32)
    r, g, b = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    lum = (r + g + b) / 3.0
    blue_over_r = b - r
    blue_over_g = b - g
    raw = ((blue_over_r > 12.0) & (blue_over_g > 4.0) & (lum > 75.0)).astype(np.uint8)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(raw, cv2.MORPH_OPEN, k_open)
    strong_river = ((blue_over_r > 28.0) & (blue_over_g > 12.0) & (lum < 215.0) & (lum > 60.0)).astype(np.uint8)
    mask = np.maximum(opened, strong_river)
    return mask.astype(np.float32)


def extract_sheet_contour_and_water_mask(rgb: np.ndarray) -> np.ndarray:
    """Extract BOTH blue water AND brown/warm topographic contour lines (for sparse-water
    steep mountain creek sheets like Assemetquagan where water is < 1% of pixels).
    """
    f = rgb.astype(np.float32)
    r, g, b = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    lum = (r + g + b) / 3.0
    water = extract_sheet_water_mask(rgb)
    brown_contours = (((r - b) > 12.0) & (lum > 60.0) & (lum < 225.0)).astype(np.float32)
    return np.clip(1.6 * water + 0.7 * brown_contours, 0.0, 1.6)


def extract_shoreline_edges(water_mask: np.ndarray, blur_sigma: float = 1.2) -> np.ndarray:
    """Extract polarity-invariant shoreline/bank edges from a binary/float water mask.
    Immune to coastal ocean fill asymmetry (blue ocean on PDF vs white ocean on Toporama)!
    """
    u8 = (np.clip(water_mask, 0.0, 1.0) > 0.25).astype(np.uint8) * 255
    edges = cv2.Canny(u8, 60, 150).astype(np.float32) / 255.0
    if blur_sigma > 0:
        edges = cv2.GaussianBlur(edges, (0, 0), sigmaX=blur_sigma)
    return edges


def _lattice_local_affine(grid: dict[str, Any], rot_deg: int, grid_spacing_m: float = 1000.0) -> list[float]:
    """Build affine mapping pixel (x, y) -> local UTM (E_rel, N_rel) anchored at
    lattice intersection (k_v=0, k_h=0) -> (0, 0), for cardinal rotation rot_deg.
    """
    W, H = grid["width"], grid["height"]
    pts_px, pts_rel = [], []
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
    """Warp sheet mask onto a north-up grid with pixel size m_per_px."""
    H, W = mask.shape[:2]
    corners = [aff_apply(local_aff, x, y) for x, y in ((0, 0), (W, 0), (W, H), (0, H))]
    e_min = math.floor(min(c[0] for c in corners) / m_per_px) * m_per_px
    e_max = math.ceil(max(c[0] for c in corners) / m_per_px) * m_per_px
    n_min = math.floor(min(c[1] for c in corners) / m_per_px) * m_per_px
    n_max = math.ceil(max(c[1] for c in corners) / m_per_px) * m_per_px
    out_w = max(8, int(round((e_max - e_min) / m_per_px)))
    out_h = max(8, int(round((n_max - n_min) / m_per_px)))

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


def _build_px2utm_from_origin(
    grid: dict[str, Any],
    zone: int,
    datum: str,
    rot_deg: int,
    origin_e_native: float,
    origin_n_native: float,
    grid_spacing_m: float = 1000.0,
    v_filter=None,
    h_filter=None,
) -> tuple[list[float], np.ndarray]:
    """Fit exact pixel -> NAD83 UTM affine (via NTv2 when datum == NAD27)."""
    W, H = grid["width"], grid["height"]
    epsg_83 = epsg_for_utm(zone, "NAD83")
    tr = Transformer.from_crs(epsg_for_utm(zone, "NAD27"), epsg_83, always_xy=True) if datum == "NAD27" else None
    pts_px, pts_83 = [], []
    for v in grid["v_lines"]:
        if not v["use"] or (v_filter is not None and not v_filter(v)):
            continue
        for h in grid["h_lines"]:
            if not h["use"] or (h_filter is not None and not h_filter(h)):
                continue
            x, y = crossing_px(v, h, W, H)
            kv, kh = v["k"], h["k"]
            if rot_deg == 0:
                er, nr = kv, -kh
            elif rot_deg == 90:
                er, nr = kh, kv
            elif rot_deg == 180:
                er, nr = -kv, kh
            else:
                er, nr = -kh, -kv
            e_nat = origin_e_native + er * grid_spacing_m
            n_nat = origin_n_native + nr * grid_spacing_m
            if tr is not None:
                e83, n83 = tr.transform(e_nat, n_nat)
            else:
                e83, n83 = e_nat, n_nat
            pts_px.append((x, y))
            pts_83.append((e83, n83))

    px2utm83, fit_res = fit_affine_lsq(np.array(pts_px), np.array(pts_83))
    if len(pts_px) >= 12 and fit_res.max() > 10.0:
        med_r = float(np.median(fit_res))
        keep = fit_res <= max(10.0, 3.0 * med_r)
        if keep.sum() >= 8 and keep.sum() < len(pts_px):
            px2utm83, fit_res = fit_affine_lsq(np.array(pts_px)[keep], np.array(pts_83)[keep])
    return px2utm83, fit_res


def _nad27_to_83_delta(zone: int, cx_83: float, cy_83: float) -> tuple[float, float]:
    epsg_83 = epsg_for_utm(zone, "NAD83")
    epsg_27 = epsg_for_utm(zone, "NAD27")
    tr_83_27 = Transformer.from_crs(epsg_83, epsg_27, always_xy=True)
    tr_27_83 = Transformer.from_crs(epsg_27, epsg_83, always_xy=True)
    cx_27, cy_27 = tr_83_27.transform(cx_83, cy_83)
    cx_back, cy_back = tr_27_83.transform(cx_27, cy_27)
    return float(cx_back - cx_27), float(cy_back - cy_27)


def _coarse_shortlist_in_zone(
    rgb: np.ndarray,
    grid: dict[str, Any],
    bbox_utm: tuple[float, float, float, float],
    zone: int,
    rotations: tuple[int, ...] = (0, 90, 180, 270),
    datums: tuple[str, ...] = ("NAD83", "NAD27"),
    grid_spacing_m: float = 1000.0,
    m_per_px: float = 20.0,
    use_contours: bool = False,
    use_edges: bool = False,
    top_k_per_mode: int = 3,
) -> list[dict[str, Any]]:
    """Run coarse FFT/NCC over `bbox_utm` and return top discrete integer-km shortlist candidates."""
    epsg_83 = epsg_for_utm(zone, "NAD83")
    wms_layers = "hydrography,hypsography" if use_contours else "hydrography"
    ref_rgb, (rx0, ry0, rx1, ry1), m = fetch_toporama_layer(bbox_utm, epsg_83, m_per_px=m_per_px, layers=wms_layers)
    ref_water = toporama_water_mask(ref_rgb)
    if use_edges:
        ref_feat = extract_shoreline_edges(ref_water, blur_sigma=1.5)
    else:
        ref_feat = cv2.GaussianBlur(ref_water, (0, 0), sigmaX=1.5)
    ref_s = ref_feat - float(ref_feat.mean())

    cx_83, cy_83 = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)
    dE_27to83, dN_27to83 = _nad27_to_83_delta(zone, cx_83, cy_83)

    sheet_mask = extract_sheet_contour_and_water_mask(rgb) if use_contours else extract_sheet_water_mask(rgb)
    candidates: list[dict[str, Any]] = []

    for rot in rotations:
        local_aff = _lattice_local_affine(grid, rot, grid_spacing_m=grid_spacing_m)
        tpl_raw, e0_loc, n1_loc = _warp_mask_to_local_northup(sheet_mask, local_aff, m)
        th, tw = tpl_raw.shape
        if th >= ref_s.shape[0] or tw >= ref_s.shape[1]:
            continue
        if use_edges:
            tpl_feat = extract_shoreline_edges(tpl_raw, blur_sigma=1.5)
        else:
            tpl_feat = cv2.GaussianBlur(tpl_raw, (0, 0), sigmaX=1.5)
        tpl = tpl_feat - float(tpl_feat.mean())
        if float(np.linalg.norm(tpl)) < 1e-3:
            continue

        ncc = cv2.matchTemplate(ref_s.astype(np.float32), tpl.astype(np.float32), cv2.TM_CCOEFF_NORMED)
        nh, nw = ncc.shape
        ncc_max3 = cv2.dilate(ncc, np.ones((3, 3), dtype=np.uint8))

        for datum in datums:
            off_e = dE_27to83 if datum == "NAD27" else 0.0
            off_n = dN_27to83 if datum == "NAD27" else 0.0
            e_km_min = int(math.ceil((rx0 - off_e - e0_loc) / grid_spacing_m))
            e_km_max = int(math.floor((rx0 + (nw - 1) * m - off_e - e0_loc) / grid_spacing_m))
            n_km_min = int(math.ceil((ry1 - (nh - 1) * m - off_n - n1_loc) / grid_spacing_m))
            n_km_max = int(math.floor((ry1 - off_n - n1_loc) / grid_spacing_m))
            if e_km_max < e_km_min or n_km_max < n_km_min:
                continue

            eks = np.arange(e_km_min, e_km_max + 1, dtype=np.int64)
            nks = np.arange(n_km_min, n_km_max + 1, dtype=np.int64)
            col_fs = (eks * grid_spacing_m + off_e + e0_loc - rx0) / m
            row_fs = (ry1 - (nks * grid_spacing_m + off_n + n1_loc)) / m
            c0s = np.rint(col_fs).astype(np.int64)
            r0s = np.rint(row_fs).astype(np.int64)
            valid_c = (c0s >= 1) & (c0s < nw - 1)
            valid_r = (r0s >= 1) & (r0s < nh - 1)
            if not (valid_c.any() and valid_r.any()):
                continue
            eks, col_fs, c0s = eks[valid_c], col_fs[valid_c], c0s[valid_c]
            nks, row_fs, r0s = nks[valid_r], row_fs[valid_r], r0s[valid_r]
            grid_scores = ncc_max3[np.ix_(r0s, c0s)]
            flat = grid_scores.ravel()
            k_take = min(top_k_per_mode, flat.size)
            top_idxs = np.argpartition(flat, -k_take)[-k_take:]
            top_idxs = top_idxs[np.argsort(flat[top_idxs])[::-1]]

            for rank_i, fidx in enumerate(top_idxs):
                sc = float(flat[int(fidx)])
                ri_b, ci_b = divmod(int(fidx), grid_scores.shape[1])
                c0, r0 = int(c0s[ci_b]), int(r0s[ri_b])
                patch = ncc[r0 - 1 : r0 + 2, c0 - 1 : c0 + 2]
                pr, pc = np.unravel_index(int(patch.argmax()), patch.shape)
                res_e = (c0 + (pc - 1) - float(col_fs[ci_b])) * m
                res_n = -(r0 + (pr - 1) - float(row_fs[ri_b])) * m
                second_sc = float(flat[int(top_idxs[1])]) if rank_i == 0 and len(top_idxs) > 1 else -1.0
                candidates.append(
                    {
                        "coarse_score": round(sc, 4),
                        "rotation_deg": rot,
                        "datum": datum,
                        "utm_zone": zone,
                        "epsg_native": epsg_for_utm(zone, datum),
                        "epsg_nad83": epsg_83,
                        "origin_e_native": float(eks[ci_b] * grid_spacing_m),
                        "origin_n_native": float(nks[ri_b] * grid_spacing_m),
                        "water_residual_e_m": round(float(res_e), 1),
                        "water_residual_n_m": round(float(res_n), 1),
                        "second_coarse_in_mode": round(second_sc, 4),
                        "from_edges": use_edges,
                    }
                )
    return candidates


def _fine_1to50k_score_candidate(
    sheet_water: np.ndarray,
    sheet_contour: np.ndarray | None,
    grid: dict[str, Any],
    cand: dict[str, Any],
    datums: tuple[str, ...] = ("NAD83", "NAD27"),
    grid_spacing_m: float = 1000.0,
    fine_m_per_px: float = 12.0,
    use_contours: bool = False,
) -> list[dict[str, Any]]:
    """Mandatory Phase 2 fine 1:50k scoring (`fine_m_per_px <= 14.0`, GUARANTEED 1:50k Toporama!).
    Evaluates BOTH datums and immediate ±1 km neighbors inside a single tight local Toporama fetch.
    Automatically blends shoreline-edge NCC on coastal/high-water sheets (fixes Natashquan s28!).
    """
    zone = int(cand["utm_zone"])
    rot = int(cand["rotation_deg"])
    epsg_83 = epsg_for_utm(zone, "NAD83")
    local_aff = _lattice_local_affine(grid, rot, grid_spacing_m=grid_spacing_m)

    mask_src = sheet_contour if (use_contours and sheet_contour is not None) else sheet_water
    tpl_raw, e0_loc, n1_loc = _warp_mask_to_local_northup(mask_src, local_aff, fine_m_per_px)
    th, tw = tpl_raw.shape
    sheet_water_frac = float((tpl_raw > 0.25).mean())

    # Approximate NAD83 footprint around this candidate (+ 1.6 km margin to test ±1 km & both datums)
    e_base = float(cand["origin_e_native"])
    n_base = float(cand["origin_n_native"])
    dE_27to83, dN_27to83 = _nad27_to_83_delta(zone, e_base + e0_loc + 0.5 * tw * fine_m_per_px, n_base + n1_loc - 0.5 * th * fine_m_per_px)
    pad = grid_spacing_m + 600.0
    rx0_req = e_base + e0_loc - pad
    rx1_req = e_base + e0_loc + tw * fine_m_per_px + max(0.0, dE_27to83) + pad
    ry0_req = n_base + n1_loc - th * fine_m_per_px - pad
    ry1_req = n_base + n1_loc + max(0.0, dN_27to83) + pad

    wms_layers = "hydrography,hypsography" if use_contours else "hydrography"
    ref_rgb, (rx0, ry0, rx1, ry1), m = fetch_toporama_layer((rx0_req, ry0_req, rx1_req, ry1_req), epsg_83, m_per_px=fine_m_per_px, layers=wms_layers)
    ref_water = toporama_water_mask(ref_rgb)
    ref_water_frac = float((ref_water > 0.25).mean())

    if th >= ref_water.shape[0] - 4 or tw >= ref_water.shape[1] - 4:
        return []

    ref_s = cv2.GaussianBlur(ref_water, (0, 0), sigmaX=1.3)
    ref_s = ref_s - float(ref_s.mean())
    tpl_s = cv2.GaussianBlur(tpl_raw, (0, 0), sigmaX=1.3)
    tpl_s = tpl_s - float(tpl_s.mean())
    if float(np.linalg.norm(tpl_s)) < 1e-3:
        return []
    ncc_water = cv2.matchTemplate(ref_s.astype(np.float32), tpl_s.astype(np.float32), cv2.TM_CCOEFF_NORMED)

    # Coastal / high-water ocean-fill polarity check: fuse Canny shoreline edges!
    coastal_mode = (not use_contours) and (sheet_water_frac > 0.22 or ref_water_frac > 0.25 or cand.get("from_edges"))
    ncc_edge = None
    if coastal_mode:
        re_s = extract_shoreline_edges(ref_water, blur_sigma=1.5)
        te_s = extract_shoreline_edges(tpl_raw, blur_sigma=1.5)
        if float(np.linalg.norm(te_s)) > 1e-3 and float(np.linalg.norm(re_s)) > 1e-3:
            re_s = re_s - float(re_s.mean())
            te_s = te_s - float(te_s.mean())
            ncc_edge = cv2.matchTemplate(re_s.astype(np.float32), te_s.astype(np.float32), cv2.TM_CCOEFF_NORMED)

    if ncc_edge is not None:
        # Pure ocean-fill asymmetry (PDF has >25% blue ocean while Toporama draws white ocean -> <12% water)
        if sheet_water_frac > 0.25 and ref_water_frac < 0.55 * sheet_water_frac:
            ncc_comb = 0.20 * np.maximum(0.0, ncc_water) + 0.80 * ncc_edge
        else:
            ncc_comb = 0.50 * ncc_water + 0.50 * ncc_edge
    else:
        ncc_comb = ncc_water

    nh, nw = ncc_comb.shape
    results: list[dict[str, Any]] = []
    # Allow ±2 px (±24 m) local search around exact integer-km alignment (tolerates small scan shift without jumping 222 m datum!)
    rad = 2
    for datum in datums:
        off_e = dE_27to83 if datum == "NAD27" else 0.0
        off_n = dN_27to83 if datum == "NAD27" else 0.0
        for de_km in (-1, 0, 1):
            for dn_km in (-1, 0, 1):
                oe = e_base + de_km * grid_spacing_m
                on = n_base + dn_km * grid_spacing_m
                col_f = (oe + off_e + e0_loc - rx0) / m
                row_f = (ry1 - (on + off_n + n1_loc)) / m
                c0, r0 = int(round(col_f)), int(round(row_f))
                if not (rad <= c0 < nw - rad and rad <= r0 < nh - rad):
                    continue
                patch = ncc_comb[r0 - rad : r0 + rad + 1, c0 - rad : c0 + rad + 1]
                pr, pc = np.unravel_index(int(patch.argmax()), patch.shape)
                sc = float(patch[pr, pc])
                res_e = (c0 + (pc - rad) - col_f) * m
                res_n = -(r0 + (pr - rad) - row_f) * m
                results.append(
                    {
                        "score": round(sc, 4),
                        "coarse_score": cand.get("coarse_score", 0.0),
                        "rotation_deg": rot,
                        "datum": datum,
                        "utm_zone": zone,
                        "epsg_native": epsg_for_utm(zone, datum),
                        "epsg_nad83": epsg_83,
                        "origin_e_native": float(oe),
                        "origin_n_native": float(on),
                        "water_residual_e_m": round(float(res_e), 1),
                        "water_residual_n_m": round(float(res_n), 1),
                        "coastal_edge_mode": bool(ncc_edge is not None),
                        "fine_m_per_px": fine_m_per_px,
                    }
                )
    return results


def _dedupe_candidates(cands: list[dict[str, Any]]) -> list[dict[str, Any]]:
    best_by_key: dict[tuple, dict[str, Any]] = {}
    for c in cands:
        key = (
            int(c["utm_zone"]),
            int(c["rotation_deg"]),
            str(c["datum"]),
            int(round(float(c["origin_e_native"]))),
            int(round(float(c["origin_n_native"]))),
        )
        if key not in best_by_key or c.get("score", c.get("coarse_score", -1.0)) > best_by_key[key].get("score", best_by_key[key].get("coarse_score", -1.0)):
            best_by_key[key] = c
    return list(best_by_key.values())


def _cand_center_utm83(grid: dict[str, Any], cand: dict[str, Any], grid_spacing_m: float = 1000.0) -> tuple[float, float]:
    local_aff = _lattice_local_affine(grid, int(cand["rotation_deg"]), grid_spacing_m=grid_spacing_m)
    e_rel, n_rel = aff_apply(local_aff, grid["width"] * 0.5, grid["height"] * 0.5)
    e_nat = float(cand["origin_e_native"]) + e_rel
    n_nat = float(cand["origin_n_native"]) + n_rel
    if cand["datum"] == "NAD27":
        tr = Transformer.from_crs(epsg_for_utm(int(cand["utm_zone"]), "NAD27"), epsg_for_utm(int(cand["utm_zone"]), "NAD83"), always_xy=True)
        e83, n83 = tr.transform(e_nat, n_nat)
        return float(e83), float(n83)
    return float(e_nat), float(n_nat)


def _dist_to_prev_km(
    grid: dict[str, Any],
    cand: dict[str, Any],
    prev_center_utm: tuple[float, float, int] | None,
    grid_spacing_m: float = 1000.0,
) -> float | None:
    if prev_center_utm is None:
        return None
    pe, pn, pzone = prev_center_utm
    ce, cn = _cand_center_utm83(grid, cand, grid_spacing_m=grid_spacing_m)
    czone = int(cand["utm_zone"])
    if czone != pzone:
        tr = Transformer.from_crs(epsg_for_utm(czone, "NAD83"), epsg_for_utm(pzone, "NAD83"), always_xy=True)
        ce, cn = tr.transform(ce, cn)
    return round(math.hypot(ce - pe, cn - pn) / 1000.0, 2)


def _run_two_phase_match(
    rgb: np.ndarray,
    grid: dict[str, Any],
    search_bbox_lonlat: tuple[float, float, float, float],
    zones: list[int],
    rotations: tuple[int, ...],
    datums: tuple[str, ...],
    preferred_datum: str | None,
    datum_override_margin: float,
    grid_spacing_m: float,
    coarse_m_per_px: float,
    fine_m_per_px: float,
    use_contours: bool = False,
    prev_center_utm: tuple[float, float, int] | None = None,
) -> dict[str, Any]:
    min_lon, min_lat, max_lon, max_lat = search_bbox_lonlat
    sheet_water = extract_sheet_water_mask(rgb)
    sheet_contour = extract_sheet_contour_and_water_mask(rgb) if use_contours else None
    sheet_water_frac = float((sheet_water > 0.25).mean())
    run_edge_pass = (not use_contours) and (sheet_water_frac > 0.22)

    coarse_pool: list[dict[str, Any]] = []
    for z in zones:
        epsg_83 = epsg_for_utm(z, "NAD83")
        tr_ll_83 = Transformer.from_crs(4326, epsg_83, always_xy=True)
        xs, ys = [], []
        for lon in (min_lon, max_lon):
            for lat in (min_lat, max_lat):
                x, y = tr_ll_83.transform(lon, lat)
                xs.append(x)
                ys.append(y)
        pad = 4000.0
        bbox_utm = (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)
        coarse_pool.extend(
            _coarse_shortlist_in_zone(
                rgb, grid, bbox_utm, z, rotations=rotations, datums=datums,
                grid_spacing_m=grid_spacing_m, m_per_px=coarse_m_per_px,
                use_contours=use_contours, use_edges=False, top_k_per_mode=3,
            )
        )
        if run_edge_pass:
            coarse_pool.extend(
                _coarse_shortlist_in_zone(
                    rgb, grid, bbox_utm, z, rotations=rotations, datums=datums,
                    grid_spacing_m=grid_spacing_m, m_per_px=min(24.0, coarse_m_per_px),
                    use_contours=False, use_edges=True, top_k_per_mode=3,
                )
            )

    # Sequential sheet-chain local search (±25 km around previous locked sheet) — rescues coastal/low-contrast sheets!
    if prev_center_utm is not None:
        pe, pn, pzone = prev_center_utm
        local_zones = sorted({z for z in zones if abs(z - pzone) <= 1})
        for z in local_zones:
            if z == pzone:
                lx, ly = pe, pn
            else:
                tr = Transformer.from_crs(epsg_for_utm(pzone, "NAD83"), epsg_for_utm(z, "NAD83"), always_xy=True)
                lx, ly = tr.transform(pe, pn)
            lbbox = (lx - 26000.0, ly - 26000.0, lx + 26000.0, ly + 26000.0)
            coarse_pool.extend(
                _coarse_shortlist_in_zone(
                    rgb, grid, lbbox, z, rotations=rotations, datums=datums,
                    grid_spacing_m=grid_spacing_m, m_per_px=16.0,
                    use_contours=use_contours, use_edges=False, top_k_per_mode=2,
                )
            )
            if sheet_water_frac > 0.15 and not use_contours:
                coarse_pool.extend(
                    _coarse_shortlist_in_zone(
                        rgb, grid, lbbox, z, rotations=rotations, datums=datums,
                        grid_spacing_m=grid_spacing_m, m_per_px=16.0,
                        use_contours=False, use_edges=True, top_k_per_mode=2,
                    )
                )

    if not coarse_pool:
        return {"ok": False, "reason": "no_candidates_fit_search_bbox"}

    # Deduplicate by spatial placement (ignoring datum, since fine phase tests BOTH datums!)
    coarse_pool.sort(key=lambda c: c["coarse_score"], reverse=True)
    shortlist: list[dict[str, Any]] = []
    seen_pos: set[tuple[int, int, int, int]] = set()
    # Keep top 8 global placements + top 4 edge placements + top 4 near-previous placements
    def _add_short(items: list[dict[str, Any]], limit: int) -> None:
        added = 0
        for c in items:
            pos_key = (int(c["utm_zone"]), int(c["rotation_deg"]), int(round(c["origin_e_native"] / grid_spacing_m)), int(round(c["origin_n_native"] / grid_spacing_m)))
            if pos_key in seen_pos:
                continue
            seen_pos.add(pos_key)
            shortlist.append(c)
            added += 1
            if added >= limit:
                break

    _add_short(coarse_pool, 8)
    _add_short([c for c in coarse_pool if c.get("from_edges")], 4)
    if prev_center_utm is not None:
        near_prev = [c for c in coarse_pool if (_dist_to_prev_km(grid, c, prev_center_utm, grid_spacing_m) or 999.0) <= 30.0]
        near_prev.sort(key=lambda c: c["coarse_score"], reverse=True)
        _add_short(near_prev, 4)

    # Phase 2: Mandatory fine 1:50k scoring (`fine_m_per_px <= 14.0`)!
    fine_cands: list[dict[str, Any]] = []
    for sc in shortlist:
        fine_cands.extend(
            _fine_1to50k_score_candidate(
                sheet_water, sheet_contour, grid, sc,
                datums=datums, grid_spacing_m=grid_spacing_m,
                fine_m_per_px=fine_m_per_px, use_contours=use_contours,
            )
        )
    fine_cands = _dedupe_candidates(fine_cands)
    if not fine_cands:
        return {"ok": False, "reason": "fine_1to50k_no_candidates"}

    for c in fine_cands:
        c["chain_jump_km"] = _dist_to_prev_km(grid, c, prev_center_utm, grid_spacing_m)

    fine_cands.sort(key=lambda c: c["score"], reverse=True)
    top = fine_cands[0]

    # Sequential sheet-chain guard: if top candidate jumps > 35 km from previous locked sheet,
    # check whether a spatially continuous candidate (<= 30 km) has a solid fine 1:50k lock!
    if prev_center_utm is not None and (top.get("chain_jump_km") or 0.0) > 35.0:
        cont = [c for c in fine_cands if c.get("chain_jump_km") is not None and c["chain_jump_km"] <= 30.0]
        if cont:
            c_best = cont[0]
            c_second = cont[1]["score"] if len(cont) > 1 else 0.0
            # Require continuous candidate to be genuinely locked (>= 0.22 and distinct from other local hypotheses)
            # OR clearly beating an ambiguous far jump (margin < 0.05)
            far_ambiguous = (top["score"] - (fine_cands[1]["score"] if len(fine_cands) > 1 else 0.0)) < 0.06
            if (c_best["score"] >= 0.25 and (c_best["score"] - c_second) >= 0.04) or (far_ambiguous and c_best["score"] >= 0.20):
                top = c_best
                fine_cands.remove(top)
                fine_cands.insert(0, top)

    # Datum prior tie-breaker at 1:50k scale:
    if preferred_datum and top["datum"] != preferred_datum:
        # Compare against the best preferred_datum candidate at the same placement (or globally)
        pref_same = [
            c for c in fine_cands
            if c["datum"] == preferred_datum
            and c["utm_zone"] == top["utm_zone"]
            and c["rotation_deg"] == top["rotation_deg"]
            and abs(c["origin_e_native"] - top["origin_e_native"]) <= grid_spacing_m
            and abs(c["origin_n_native"] - top["origin_n_native"]) <= grid_spacing_m
        ]
        pref_best = pref_same[0] if pref_same else next((c for c in fine_cands if c["datum"] == preferred_datum), None)
        if pref_best is not None and (top["score"] - pref_best["score"]) <= datum_override_margin:
            top = pref_best
            fine_cands.remove(top)
            fine_cands.insert(0, top)

    # Compute margin against best OTHER distinct placement or datum!
    others = [c for c in fine_cands[1:]]
    runner_up = others[0]["score"] if others else 0.0
    margin = round(top["score"] - runner_up, 4)

    px2utm83, fit_res = _build_px2utm_from_origin(
        grid,
        zone=int(top["utm_zone"]),
        datum=str(top["datum"]),
        rot_deg=int(top["rotation_deg"]),
        origin_e_native=float(top["origin_e_native"]),
        origin_n_native=float(top["origin_n_native"]),
        grid_spacing_m=grid_spacing_m,
    )
    return {
        "ok": True,
        "best": top,
        "margin_over_second": margin,
        "top_5_candidates": fine_cands[:5],
        "px2utm_nad83": px2utm83,
        "fit_rms_m": round(float(np.sqrt(np.mean(fit_res ** 2))), 2),
        "fit_max_m": round(float(fit_res.max()), 2),
        "n_crossings": int(len(fit_res)),
        "matched_with_contours": bool(use_contours),
    }


def match_gridded_sheet_to_water(
    rgb: np.ndarray,
    grid: dict[str, Any],
    search_bbox_lonlat: tuple[float, float, float, float],
    rotations: tuple[int, ...] = (0, 90, 180, 270),
    datums: tuple[str, ...] = ("NAD83", "NAD27"),
    preferred_datum: str | None = None,
    datum_override_margin: float = 0.05,
    grid_spacing_m: float = 1000.0,
    m_per_px: float = 20.0,
    fine_m_per_px: float = 12.0,
    prev_center_utm: tuple[float, float, int] | None = None,
) -> dict[str, Any]:
    """Two-phase gridded sheet registration with mandatory fine 1:50k verification (`fine_m_per_px <= 14 m`)."""
    min_lon, min_lat, max_lon, max_lat = search_bbox_lonlat
    z_lo = utm_zone_for_lon(min_lon - 0.25)
    z_hi = utm_zone_for_lon(max_lon + 0.25)
    zones = list(range(z_lo, z_hi + 1))
    fine_m = min(14.0, float(fine_m_per_px))

    best_res = _run_two_phase_match(
        rgb, grid, search_bbox_lonlat, zones, rotations, datums,
        preferred_datum=preferred_datum, datum_override_margin=datum_override_margin,
        grid_spacing_m=grid_spacing_m, coarse_m_per_px=m_per_px, fine_m_per_px=fine_m,
        use_contours=False, prev_center_utm=prev_center_utm,
    )
    if not best_res.get("ok"):
        return best_res

    # Sparse-water mountain-creek fallback (e.g. Assemetquagan): boost with 1:50k hypsography contours!
    if best_res["margin_over_second"] < 0.08 or best_res["best"]["score"] < 0.30:
        rc = _run_two_phase_match(
            rgb, grid, search_bbox_lonlat, zones, rotations, datums,
            preferred_datum=preferred_datum, datum_override_margin=datum_override_margin,
            grid_spacing_m=grid_spacing_m, coarse_m_per_px=m_per_px, fine_m_per_px=fine_m,
            use_contours=True, prev_center_utm=prev_center_utm,
        )
        if rc.get("ok") and rc["margin_over_second"] > best_res["margin_over_second"] + 0.01:
            return rc
    return best_res


def _warp_mask_with_affine(
    mask: np.ndarray,
    px2utm: list[float],
    e_min: float,
    n_max: float,
    out_w: int,
    out_h: int,
    m_per_px: float,
    seam_split: dict[str, Any] | None = None,
) -> np.ndarray:
    def _one(aff: list[float], src: np.ndarray) -> np.ndarray:
        a, b, c, d, e, f = aff
        M = np.array(
            [
                [a / m_per_px, c / m_per_px, (e - e_min) / m_per_px],
                [-b / m_per_px, -d / m_per_px, (n_max - f) / m_per_px],
            ],
            dtype=np.float32,
        )
        return cv2.warpAffine(src, M, (out_w, out_h), flags=cv2.INTER_AREA, borderValue=0.0)

    if seam_split and seam_split.get("px2utm_lo") and seam_split.get("px2utm_hi"):
        H, W = mask.shape[:2]
        m_lo = mask.copy()
        m_hi = mask.copy()
        c_px = int(round(float(seam_split["coord_px"])))
        if seam_split["axis"] == "y":
            m_lo[max(0, c_px) :, :] = 0.0
            m_hi[: max(0, c_px), :] = 0.0
        else:
            m_lo[:, max(0, c_px) :] = 0.0
            m_hi[:, : max(0, c_px)] = 0.0
        return np.maximum(_one(seam_split["px2utm_lo"], m_lo), _one(seam_split["px2utm_hi"], m_hi))
    return _one(px2utm, mask)


def _measure_patch_offset_m(
    ref_feat: np.ndarray,
    tpl_feat: np.ndarray,
    pad_px: int,
    m_per_px: float,
) -> tuple[float, float, float, float]:
    """Measure exact (dx_m, dy_m, offset_m, ncc) needed to shift `tpl_feat` onto `ref_feat`.
    `ref_feat` surrounds `tpl_feat` with `pad_px` border on all 4 sides.

    Sign convention:
      If a feature in `tpl_feat` is found at `(px, py)` inside `ref_feat` instead of `(pad_px, pad_px)`,
      then the feature's TRUE UTM position is shifted by:
        dx_m = +(px - pad_px) * m_per_px   (Easting increases right)
        dy_m = -(py - pad_px) * m_per_px   (Northing decreases down)
      So adding `(dx_m, dy_m)` to `px2utm[4], px2utm[5]` aligns the sheet onto `ref_feat`!
    """
    th, tw = tpl_feat.shape
    rh, rw = ref_feat.shape
    if th < 20 or tw < 20 or rh < th + 2 * pad_px or rw < tw + 2 * pad_px:
        return 0.0, 0.0, 999.0, 0.0
    t_zero = tpl_feat - float(tpl_feat.mean())
    if float(np.linalg.norm(t_zero)) < 1e-3:
        return 0.0, 0.0, 999.0, 0.0
    # Crop exact search region of ref_feat (size th+2*pad_px by tw+2*pad_px)
    r_sub = ref_feat[: th + 2 * pad_px, : tw + 2 * pad_px]
    r_zero = r_sub - float(r_sub.mean())
    if float(np.linalg.norm(r_zero)) < 1e-3:
        return 0.0, 0.0, 999.0, 0.0
    ncc = cv2.matchTemplate(r_zero.astype(np.float32), t_zero.astype(np.float32), cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(ncc)
    px, py = max_loc
    dx_px = float(px - pad_px)
    dy_px = float(py - pad_px)
    # Quadratic sub-pixel peak interpolation
    if 1 <= px < ncc.shape[1] - 1:
        l, c, r = ncc[py, px - 1], ncc[py, px], ncc[py, px + 1]
        denom = 2.0 * (l - 2.0 * c + r)
        if abs(denom) > 1e-6:
            dx_px += float((l - r) / denom)
    if 1 <= py < ncc.shape[0] - 1:
        u, c, d = ncc[py - 1, px], ncc[py, px], ncc[py + 1, px]
        denom = 2.0 * (u - 2.0 * c + d)
        if abs(denom) > 1e-6:
            dy_px += float((u - d) / denom)
    dx_m = float(dx_px * m_per_px)
    dy_m = float(-dy_px * m_per_px)
    return round(dx_m, 1), round(dy_m, 1), round(math.hypot(dx_m, dy_m), 1), round(float(max_val), 3)


def verify_sheet_alignment_quadrants(
    rgb: np.ndarray,
    px2utm: list[float],
    frame_px: list[tuple[float, float]],
    epsg: int,
    m_per_px: float = 6.0,
    max_search_m: float = 140.0,
    seam_split: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Post-warp unclamped (±140 m) 1:50k Toporama ground-truth alignment check
    across the whole sheet AND each of its 4 quadrants (NW, NE, SW, SE).
    """
    corners_utm = [aff_apply(px2utm, x, y) for x, y in frame_px]
    e_min = math.floor(min(c[0] for c in corners_utm) / m_per_px) * m_per_px
    e_max = math.ceil(max(c[0] for c in corners_utm) / m_per_px) * m_per_px
    n_min = math.floor(min(c[1] for c in corners_utm) / m_per_px) * m_per_px
    n_max = math.ceil(max(c[1] for c in corners_utm) / m_per_px) * m_per_px
    out_w = max(64, int(round((e_max - e_min) / m_per_px)))
    out_h = max(64, int(round((n_max - n_min) / m_per_px)))

    sheet_water = extract_sheet_water_mask(rgb)
    w_sheet = _warp_mask_with_affine(sheet_water, px2utm, e_min, n_max, out_w, out_h, m_per_px, seam_split=seam_split)
    water_frac = float((w_sheet > 0.25).mean())
    use_contours = water_frac < 0.015
    if use_contours:
        sheet_cw = extract_sheet_contour_and_water_mask(rgb)
        w_sheet = _warp_mask_with_affine(sheet_cw, px2utm, e_min, n_max, out_w, out_h, m_per_px, seam_split=seam_split)

    pad_px = max(12, int(round(max_search_m / m_per_px)))
    pad_m = pad_px * m_per_px
    wms_layers = "hydrography,hypsography" if use_contours else "hydrography"
    ref_rgb, (rx0, ry0, rx1, ry1), m = fetch_toporama_layer(
        (e_min - pad_m, n_min - pad_m, e_max + pad_m, n_max + pad_m),
        epsg=epsg,
        m_per_px=m_per_px,
        layers=wms_layers,
    )
    ref_w = toporama_water_mask(ref_rgb)
    # Align exact pixel slice in ref_w corresponding to [e_min - pad_m .. e_max + pad_m]
    c_off = int(round((e_min - pad_m - rx0) / m))
    r_off = int(round((ry1 - (n_max + pad_m)) / m))
    need_w = out_w + 2 * pad_px
    need_h = out_h + 2 * pad_px
    if c_off < 0 or r_off < 0 or c_off + need_w > ref_w.shape[1] or r_off + need_h > ref_w.shape[0]:
        return {"ok": False, "whole_offset_m": 999.0, "whole_ncc": 0.0, "quad_max_offset_m": 999.0, "quad_spread_m": 0.0, "quads": []}

    ref_crop = ref_w[r_off : r_off + need_h, c_off : c_off + need_w]
    coastal = (not use_contours) and (water_frac > 0.22 or float((ref_crop > 0.25).mean()) > 0.25)

    def _feat(arr: np.ndarray) -> np.ndarray:
        if coastal:
            return extract_shoreline_edges(arr, blur_sigma=1.5)
        return cv2.GaussianBlur(arr, (0, 0), sigmaX=1.3)

    ref_f = _feat(ref_crop)
    sh_f = _feat(w_sheet)

    wdx, wdy, woff, wncc = _measure_patch_offset_m(ref_f, sh_f, pad_px, m)

    # 4-quadrant evaluation (NW, NE, SW, SE)
    mid_r, mid_c = out_h // 2, out_w // 2
    q_specs = [
        ("NW", 0, mid_r, 0, mid_c),
        ("NE", 0, mid_r, mid_c, out_w),
        ("SW", mid_r, out_h, 0, mid_c),
        ("SE", mid_r, out_h, mid_c, out_w),
    ]
    quads = []
    valid_vecs = []
    for qname, r0, r1, c0, c1 in q_specs:
        q_sh = sh_f[r0:r1, c0:c1]
        q_ref = ref_f[r0 : r1 + 2 * pad_px, c0 : c1 + 2 * pad_px]
        # Skip empty/dry quadrants with near-zero feature signal
        if float((w_sheet[r0:r1, c0:c1] > 0.2).mean()) < 0.004:
            quads.append({"quad": qname, "dx_m": None, "dy_m": None, "offset_m": None, "ncc": 0.0, "valid": False})
            continue
        qdx, qdy, qoff, qncc = _measure_patch_offset_m(q_ref, q_sh, pad_px, m)
        is_val = qncc >= 0.22 and qoff < 900.0
        quads.append({"quad": qname, "dx_m": qdx, "dy_m": qdy, "offset_m": qoff, "ncc": qncc, "valid": is_val})
        if is_val:
            valid_vecs.append((qdx, qdy, qoff))

    if valid_vecs:
        quad_max_off = round(max(v[2] for v in valid_vecs), 1)
        quad_med_off = round(float(np.median([v[2] for v in valid_vecs])), 1)
        spread = 0.0
        for i in range(len(valid_vecs)):
            for j in range(i + 1, len(valid_vecs)):
                spread = max(spread, math.hypot(valid_vecs[i][0] - valid_vecs[j][0], valid_vecs[i][1] - valid_vecs[j][1]))
        quad_spread = round(spread, 1)
    else:
        quad_max_off = woff
        quad_med_off = woff
        quad_spread = 0.0

    return {
        "ok": True,
        "m_per_px": m,
        "used_contours": use_contours,
        "coastal_edge_mode": coastal,
        "whole_dx_m": wdx,
        "whole_dy_m": wdy,
        "whole_offset_m": woff,
        "whole_ncc": wncc,
        "quad_median_offset_m": quad_med_off,
        "quad_max_offset_m": quad_max_off,
        "quad_spread_m": quad_spread,
        "n_valid_quads": len(valid_vecs),
        "quads": quads,
    }


def try_piecewise_seam_split(
    rgb: np.ndarray,
    grid: dict[str, Any],
    best: dict[str, Any],
    frame_px: list[tuple[float, float]],
    grid_spacing_m: float = 1000.0,
) -> dict[str, Any] | None:
    """Detect & solve an internal NTS sheet paste seam (e.g. Aigle-Désert s01 with 72 m jump
    and 0.43° slope kink between two pasted 1:50k paper scans!).
    Splits along the sharpest vertical/horizontal line-slope discontinuity, fits independent
    affines for each half, and aligns each half independently to 1:50k Toporama at 6 m/px.
    """
    zone = int(best["utm_zone"])
    datum = str(best["datum"])
    rot = int(best["rotation_deg"])
    oe = float(best["origin_e_native"])
    on = float(best["origin_n_native"])
    epsg_83 = epsg_for_utm(zone, "NAD83")

    best_split = None
    best_rms = 1e9
    for axis, lines in (("y", [h for h in grid["h_lines"] if h["use"]]), ("x", [v for v in grid["v_lines"] if v["use"]])):
        lines_sorted = sorted(lines, key=lambda ln: ln["pos"])
        if len(lines_sorted) < 6:
            continue
        for idx in range(2, len(lines_sorted) - 2):
            coord_px = 0.5 * (lines_sorted[idx]["pos"] + lines_sorted[idx + 1]["pos"])
            ks_lo = {ln["k"] for ln in lines_sorted[: idx + 1]}
            ks_hi = {ln["k"] for ln in lines_sorted[idx + 1 :]}
            if axis == "y":
                aff_lo, res_lo = _build_px2utm_from_origin(grid, zone, datum, rot, oe, on, grid_spacing_m, h_filter=lambda h, s=ks_lo: h["k"] in s)
                aff_hi, res_hi = _build_px2utm_from_origin(grid, zone, datum, rot, oe, on, grid_spacing_m, h_filter=lambda h, s=ks_hi: h["k"] in s)
            else:
                aff_lo, res_lo = _build_px2utm_from_origin(grid, zone, datum, rot, oe, on, grid_spacing_m, v_filter=lambda v, s=ks_lo: v["k"] in s)
                aff_hi, res_hi = _build_px2utm_from_origin(grid, zone, datum, rot, oe, on, grid_spacing_m, v_filter=lambda v, s=ks_hi: v["k"] in s)
            comb_rms = float(np.sqrt(np.mean(np.concatenate([res_lo, res_hi]) ** 2)))
            if comb_rms < best_rms:
                best_rms = comb_rms
                best_split = {
                    "axis": axis,
                    "coord_px": round(coord_px, 1),
                    "split_rms_m": round(comb_rms, 2),
                    "px2utm_lo": aff_lo,
                    "px2utm_hi": aff_hi,
                }

    if best_split is None:
        return None

    # Refine EACH half independently against 1:50k Toporama at 6 m/px (±140 m)!
    H, W = rgb.shape[:2]
    c_px = float(best_split["coord_px"])
    if best_split["axis"] == "y":
        f_lo = [(2.0, 2.0), (W - 2.0, 2.0), (W - 2.0, c_px), (2.0, c_px)]
        f_hi = [(2.0, c_px), (W - 2.0, c_px), (W - 2.0, H - 2.0), (2.0, H - 2.0)]
    else:
        f_lo = [(2.0, 2.0), (c_px, 2.0), (c_px, H - 2.0), (2.0, H - 2.0)]
        f_hi = [(c_px, 2.0), (W - 2.0, 2.0), (W - 2.0, H - 2.0), (c_px, H - 2.0)]

    for key, f_half in (("px2utm_lo", f_lo), ("px2utm_hi", f_hi)):
        aff = list(best_split[key])
        # Mask out the other half of RGB before measuring offset
        rgb_h = rgb.copy()
        ci = int(round(c_px))
        if best_split["axis"] == "y":
            if key == "px2utm_lo":
                rgb_h[ci:, :] = 255
            else:
                rgb_h[:ci, :] = 255
        else:
            if key == "px2utm_lo":
                rgb_h[:, ci:] = 255
            else:
                rgb_h[:, :ci] = 255
        v = verify_sheet_alignment_quadrants(rgb_h, aff, f_half, epsg_83, m_per_px=6.0, max_search_m=140.0)
        if v.get("ok") and v["whole_ncc"] >= 0.25 and 4.0 <= v["whole_offset_m"] <= 135.0:
            aff[4] = float(aff[4]) + float(v["whole_dx_m"])
            aff[5] = float(aff[5]) + float(v["whole_dy_m"])
            best_split[key] = aff
            best_split[f"{key}_shift_m"] = [v["whole_dx_m"], v["whole_dy_m"]]
        else:
            best_split[f"{key}_shift_m"] = [0.0, 0.0]

    # Verify full 4-quadrant alignment with the seam split applied!
    v_after = verify_sheet_alignment_quadrants(rgb, best_split["px2utm_lo"], frame_px, epsg_83, m_per_px=6.0, max_search_m=140.0, seam_split=best_split)
    best_split["verify_after"] = v_after
    return best_split
