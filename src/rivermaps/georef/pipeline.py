"""Generalized Stage 1 georeferencing pipeline for gridded river map guides.

Usage:
  .venv/bin/python -m rivermaps.georef.pipeline --guide riviere-bonaventure-bernard-goutier-2021

For every river_sheet listed in guides/<slug>/manifest.json:
  1. Extracts clean base map image in exact unrotated MediaBox/CropBox space (`pdf_image.py`)
     with `px2pt` (stitching tiled multi-strip rasters like Saint-Maurice p3/p4 automatically).
  2. Detects UTM grid lines & optional frame (`grid_detector.py`).
  3. Automatically registers integer-km origin, rotation, and datum (NAD83 vs NAD27)
     via two-phase matching with MANDATORY fine 1:50k Toporama verification (`m <= 12 m/px`),
     coastal shoreline-edge NCC, and sequential sheet-chain continuity (`water_match.py`).
  4. Runs post-warp unclamped (±140 m) 4-quadrant 1:50k Toporama ground-truth check (`6 m/px`),
     applying coherent sub-grid refinement for vintage paper shifts or piecewise seam splits
     for pasted multi-NTS pages (e.g. Aigle-Désert s01), and enforcing fail-loud quarantine
     (`ok=False`) whenever verification fails.
  5. Warps north-up 4 m GeoTIFF (`data_cache/georef/<slug>/sheetNN.tif`) clipped cleanly to frame.
  6. Runs signed-blue (`clip(B-R,0,100)`) cross-zone-capable ±260 m sheet-to-sheet overlap checks
     emitting EVERY consecutive pair (including `DISJOINT` + `gap_km`), and renders crisp 1-px cyan
     `sheetNN_overlay.jpg` + 5-panel `sheetNN_quads.jpg` (deleting stale overlays on `--no-overlays`).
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
from osgeo import gdal, osr
from PIL import Image, ImageDraw
from pyproj import Transformer
from shapely.geometry import Polygon

from ..config import GUIDES_DIR, get_allmaps_dir, get_cache_dir, write_rfc7946_geojson
from ..hydro.imagery import Scene
from ..hydro.toporama import fetch_toporama_layer, lookup_geoname, toporama_water_mask
from .affine import aff_apply, aff_compose, aff_invert, lonlat_to_nts, nts_to_bbox
from .grid_detector import crossing_px, detect_grid, save_grid_preview
from .pdf_image import extract_page_base_image
from .water_match import (
    match_gridded_sheet_to_water,
    try_piecewise_seam_split,
    verify_sheet_alignment_quadrants,
)

gdal.UseExceptions()
gdal.PushErrorHandler("CPLQuietErrorHandler")


def compute_guide_search_bbox(manifest: dict[str, Any]) -> tuple[float, float, float, float]:
    """Derive WGS84 search bbox from manifest NTS sheets, falling back to GeoNames landmarks."""
    boxes = []
    for raw in manifest.get("nts_sheets") or []:
        tok = raw.strip().upper().replace(" ", "")
        if "-" in tok:
            parts = tok.split("-")
            base = parts[0]
            try:
                boxes.append(nts_to_bbox(base))
            except Exception:
                pass
            if len(parts[1]) <= 2 and len(base) >= 3:
                try:
                    boxes.append(nts_to_bbox(base[:3] + parts[1].zfill(2)))
                except Exception:
                    pass
            else:
                try:
                    boxes.append(nts_to_bbox(parts[1]))
                except Exception:
                    pass
        else:
            try:
                boxes.append(nts_to_bbox(tok))
            except Exception:
                pass

    if boxes:
        return (
            min(b[0] for b in boxes) - 0.25,
            min(b[1] for b in boxes) - 0.15,
            max(b[2] for b in boxes) + 0.25,
            max(b[3] for b in boxes) + 0.15,
        )

    lons, lats = [], []
    for name in (manifest.get("named_landmarks") or [])[:8]:
        try:
            for item in lookup_geoname(name, province="24")[:2]:
                lons.append(float(item["longitude"]))
                lats.append(float(item["latitude"]))
        except Exception:
            continue
    if lons:
        return (min(lons) - 0.35, min(lats) - 0.25, max(lons) + 0.35, max(lats) + 0.25)
    raise RuntimeError("Could not determine search bbox from manifest NTS sheets or landmarks")


def sheet_frame_corners_px(grid: dict[str, Any]) -> list[tuple[float, float]]:
    W, H = grid["width"], grid["height"]
    fv, fh = grid.get("frame_v") or {}, grid.get("frame_h") or {}
    if "lo" in fv and "hi" in fv and "lo" in fh and "hi" in fh:
        return [
            crossing_px(fv["lo"], fh["lo"], W, H),
            crossing_px(fv["hi"], fh["lo"], W, H),
            crossing_px(fv["hi"], fh["hi"], W, H),
            crossing_px(fv["lo"], fh["hi"], W, H),
        ]
    return [(2.0, 2.0), (W - 2.0, 2.0), (W - 2.0, H - 2.0), (2.0, H - 2.0)]


def warp_sheet_geotiff(
    rgb: np.ndarray,
    px2utm: list[float],
    frame_px: list[tuple[float, float]],
    epsg: int,
    out_tif: Path,
    pixel_m: float = 4.0,
    seam_split: dict[str, Any] | None = None,
) -> tuple[float, float, float, float]:
    """Warp oriented sheet RGB into north-up GeoTIFF clipped to frame_px (supports piecewise seam splits)."""
    H, W = rgb.shape[:2]
    if seam_split and seam_split.get("px2utm_lo") and seam_split.get("px2utm_hi"):
        corners_utm = [aff_apply(seam_split["px2utm_lo"], x, y) for x, y in frame_px] + [
            aff_apply(seam_split["px2utm_hi"], x, y) for x, y in frame_px
        ]
    else:
        corners_utm = [aff_apply(px2utm, x, y) for x, y in frame_px]
    e_min = math.floor(min(c[0] for c in corners_utm) / pixel_m) * pixel_m
    e_max = math.ceil(max(c[0] for c in corners_utm) / pixel_m) * pixel_m
    n_min = math.floor(min(c[1] for c in corners_utm) / pixel_m) * pixel_m
    n_max = math.ceil(max(c[1] for c in corners_utm) / pixel_m) * pixel_m
    out_w = int(round((e_max - e_min) / pixel_m))
    out_h = int(round((n_max - n_min) / pixel_m))

    def _mat(aff: list[float]) -> np.ndarray:
        a, b, c, d, e, f = aff
        return np.array(
            [
                [a / pixel_m, c / pixel_m, (e - e_min) / pixel_m],
                [-b / pixel_m, -d / pixel_m, (n_max - f) / pixel_m],
            ],
            dtype=np.float32,
        )

    if seam_split and seam_split.get("px2utm_lo") and seam_split.get("px2utm_hi"):
        w_lo = cv2.warpAffine(rgb, _mat(seam_split["px2utm_lo"]), (out_w, out_h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
        w_hi = cv2.warpAffine(rgb, _mat(seam_split["px2utm_hi"]), (out_w, out_h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
        src_lo = np.zeros((H, W), dtype=np.uint8)
        src_hi = np.zeros((H, W), dtype=np.uint8)
        fpoly = np.array(frame_px, dtype=np.int32)
        cv2.fillPoly(src_lo, [fpoly], 255)
        cv2.fillPoly(src_hi, [fpoly], 255)
        c_px = int(round(float(seam_split["coord_px"])))
        if seam_split["axis"] == "y":
            src_lo[max(0, c_px) :, :] = 0
            src_hi[: max(0, c_px), :] = 0
        else:
            src_lo[:, max(0, c_px) :] = 0
            src_hi[:, : max(0, c_px)] = 0
        m_lo = cv2.warpAffine(src_lo, _mat(seam_split["px2utm_lo"]), (out_w, out_h), flags=cv2.INTER_NEAREST, borderValue=0) > 128
        m_hi = cv2.warpAffine(src_hi, _mat(seam_split["px2utm_hi"]), (out_w, out_h), flags=cv2.INTER_NEAREST, borderValue=0) > 128
        warped = w_lo.copy()
        warped[m_hi] = w_hi[m_hi]
        mask = np.where(m_lo | m_hi, 255, 0).astype(np.uint8)
    else:
        warped = cv2.warpAffine(rgb, _mat(px2utm), (out_w, out_h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
        poly_out = np.array(
            [[(eu - e_min) / pixel_m, (n_max - nu) / pixel_m] for eu, nu in corners_utm],
            dtype=np.int32,
        )
        mask = np.zeros((out_h, out_w), dtype=np.uint8)
        cv2.fillPoly(mask, [poly_out], 255)

    out_tif.parent.mkdir(parents=True, exist_ok=True)
    drv = gdal.GetDriverByName("GTiff")
    ds = drv.Create(
        str(out_tif),
        out_w,
        out_h,
        4,
        gdal.GDT_Byte,
        options=["COMPRESS=DEFLATE", "TILED=YES", "PREDICTOR=2", "ALPHA=YES"],
    )
    ds.SetGeoTransform((e_min, pixel_m, 0.0, n_max, 0.0, -pixel_m))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(int(epsg))
    ds.SetProjection(srs.ExportToWkt())
    for band_i in range(3):
        ds.GetRasterBand(band_i + 1).WriteArray(warped[:, :, band_i])
    ds.GetRasterBand(4).WriteArray(mask)
    ds.FlushCache()
    ds = None
    return (e_min, n_min, e_max, n_max)


def render_verify_overlay(
    tif_path: Path,
    epsg: int,
    sheet_label: str,
    meta_summary: str,
    out_jpg: Path,
    quad_info: dict[str, Any] | None = None,
) -> None:
    """Render crisp 50% opacity warped sheet over ESRI satellite + 1-px bright cyan 1:50k Toporama
    hydrography, PLUS a 5-panel `*_quads.jpg` high-res (4 m/px) 4-quadrant inspection montage.
    """
    ds = gdal.Open(str(tif_path))
    gt = ds.GetGeoTransform()
    w, h = ds.RasterXSize, ds.RasterYSize
    x0, y1 = gt[0], gt[3]
    x1, y0 = x0 + w * gt[1], y1 + h * gt[5]
    sheet_rgb = np.stack([ds.GetRasterBand(i).ReadAsArray() for i in (1, 2, 3)], axis=2)
    alpha = ds.GetRasterBand(4).ReadAsArray() > 128
    ds = None

    scale = min(1.0, 1200.0 / max(w, h))
    rw, rh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
    m_per_px = (x1 - x0) / rw
    sheet_s = cv2.resize(sheet_rgb, (rw, rh), interpolation=cv2.INTER_AREA)
    alpha_s = cv2.resize(alpha.astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST) > 0

    zoom = 14 if (x1 - x0) > 6000 else 15
    sat = Scene(x0, y0, x1, y1, epsg=epsg, m_per_px=m_per_px, zoom=zoom).rgb
    sat_s = cv2.resize(sat, (rw, rh), interpolation=cv2.INTER_AREA)

    # Fetch GUARANTEED 1:50k Toporama hydrography (`<= 8.0 m/px`) with crisp 1-px cyan edges (NO dilation bloat!)
    hydro_m = min(8.0, max(4.0, m_per_px))
    hydro_rgb, _, _ = fetch_toporama_layer((x0, y0, x1, y1), epsg=epsg, m_per_px=hydro_m, layers="hydrography")
    hydro_w = toporama_water_mask(hydro_rgb)
    hydro_s = cv2.resize(hydro_w, (rw, rh), interpolation=cv2.INTER_NEAREST) > 0.3
    edges = cv2.Canny((hydro_s.astype(np.uint8) * 255), 50, 150) > 0

    blend = sat_s.copy()
    blend[alpha_s] = (0.52 * sheet_s[alpha_s] + 0.48 * sat_s[alpha_s]).astype(np.uint8)
    blend[edges] = np.array([0, 255, 255], dtype=np.uint8)

    bar_h = 34
    canvas = np.zeros((rh + bar_h, rw, 3), dtype=np.uint8)
    canvas[bar_h:] = blend
    im = Image.fromarray(canvas)
    dr = ImageDraw.Draw(im)
    dr.text((10, 9), f"{sheet_label} | {meta_summary} | 1px Cyan = 1:50k Toporama", fill=(255, 255, 100))
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_jpg, quality=88)

    # Also render crisp 4-quadrant high-res zoom montage (`sheetNN_quads.jpg`)
    if quad_info and quad_info.get("quads"):
        q_size = 440
        panels = []
        # Full-res hydrography edges at 4 m/px matching sheet_rgb (h, w)
        h_hi = cv2.resize(hydro_w, (w, h), interpolation=cv2.INTER_NEAREST) > 0.3
        e_hi = cv2.Canny((h_hi.astype(np.uint8) * 255), 50, 150) > 0
        sat_hi = cv2.resize(sat_s, (w, h), interpolation=cv2.INTER_LINEAR)
        blend_hi = sat_hi.copy()
        blend_hi[alpha] = (0.55 * sheet_rgb[alpha] + 0.45 * sat_hi[alpha]).astype(np.uint8)
        blend_hi[e_hi] = np.array([0, 255, 255], dtype=np.uint8)

        q_coords = {
            "NW": (int(0.25 * h), int(0.25 * w)),
            "NE": (int(0.25 * h), int(0.75 * w)),
            "SW": (int(0.75 * h), int(0.25 * w)),
            "SE": (int(0.75 * h), int(0.75 * w)),
        }
        q_by_name = {q["quad"]: q for q in quad_info["quads"]}
        half_p = q_size // 2
        for qname in ("NW", "NE", "SW", "SE"):
            cr, cc = q_coords[qname]
            r0 = max(0, min(h - q_size, cr - half_p))
            c0 = max(0, min(w - q_size, cc - half_p))
            crop = blend_hi[r0 : min(h, r0 + q_size), c0 : min(w, c0 + q_size)]
            if crop.shape[0] != q_size or crop.shape[1] != q_size:
                crop = cv2.resize(crop, (q_size, q_size), interpolation=cv2.INTER_AREA)
            pim = Image.fromarray(crop)
            pdr = ImageDraw.Draw(pim)
            q = q_by_name.get(qname, {})
            lbl = (
                f"{qname}: off={q.get('offset_m')}m (dx={q.get('dx_m')},dy={q.get('dy_m')}) ncc={q.get('ncc')}"
                if q.get("valid")
                else f"{qname}: sparse/no-signal"
            )
            pdr.rectangle([0, 0, q_size, 22], fill=(0, 0, 0))
            pdr.text((6, 4), lbl, fill=(0, 255, 255) if (q.get("offset_m") or 0) <= 20 else (255, 100, 100))
            panels.append(np.asarray(pim))
        top_row = np.hstack([panels[0], np.full((q_size, 4, 3), 40, dtype=np.uint8), panels[1]])
        bot_row = np.hstack([panels[2], np.full((q_size, 4, 3), 40, dtype=np.uint8), panels[3]])
        grid_img = np.vstack([top_row, np.full((4, top_row.shape[1], 3), 40, dtype=np.uint8), bot_row])
        q_canvas = np.zeros((grid_img.shape[0] + bar_h, grid_img.shape[1], 3), dtype=np.uint8)
        q_canvas[bar_h:] = grid_img
        qim = Image.fromarray(q_canvas)
        qdr = ImageDraw.Draw(qim)
        qdr.text((10, 9), f"{sheet_label} 4-Quad 4m/px | {meta_summary}", fill=(255, 255, 100))
        qim.save(out_jpg.with_name(out_jpg.name.replace("_overlay.jpg", "_quads.jpg")), quality=88)


def _signed_blue_water_feature(rgb: np.ndarray) -> np.ndarray:
    """Signed blue water excess `clip(B - R - 15, 0, 100)` — eliminates red/brown annotation
    false alarms (Delay bug) AND suppresses green-forest baseline (`B - R ~ +11`) that created
    step edges along tilted cross-zone border wedges (Petawawa s06-s07 bug)!
    """
    f = rgb.astype(np.float32)
    blue_excess = np.clip(f[:, :, 2] - f[:, :, 0] - 15.0, 0.0, 100.0)
    return cv2.GaussianBlur(blue_excess, (0, 0), 1.5)


def _masked_ncc(
    f1: np.ndarray,
    a1: np.ndarray,
    f2: np.ndarray,
    a2: np.ndarray,
    pad_px: int,
) -> np.ndarray:
    """Exact both-sides-valid masked Pearson NCC over shifts in `[-pad_px, +pad_px]`.

    Unlike OpenCV's `matchTemplate(..., mask=tpl_mask)` (which still correlates against
    zero-padded invalid pixels of `f1` along tilted cross-zone wedges!), this evaluates
    exact zero-mean normalized cross-correlation strictly over the dynamic intersection
    mask `a1(x) & a2(x - d)` at every shift `d` via 6 fast FFT `TM_CCORR` calls.
    """
    hh, ww = f1.shape
    m1 = a1.astype(bool)
    m2_full = a2.astype(bool)
    m2 = m2_full[pad_px : hh - pad_px, pad_px : ww - pad_px]
    # Center by global valid means so float32 sum-of-squares never loses precision
    mu1 = float(f1[m1].mean()) if m1.any() else 0.0
    mu2 = float(f2[m2_full].mean()) if m2_full.any() else 0.0
    a_img = np.where(m1, f1.astype(np.float32) - mu1, 0.0).astype(np.float32)
    b_tpl = np.where(m2, f2[pad_px : hh - pad_px, pad_px : ww - pad_px].astype(np.float32) - mu2, 0.0).astype(
        np.float32
    )
    ma = m1.astype(np.float32)
    mb = m2.astype(np.float32)

    def _xcorr(img: np.ndarray, tpl: np.ndarray) -> np.ndarray:
        return cv2.matchTemplate(img, tpl, cv2.TM_CCORR).astype(np.float64)

    n_valid = _xcorr(ma, mb)
    sum_a = _xcorr(a_img, mb)
    sum_a2 = _xcorr(a_img * a_img, mb)
    sum_b = _xcorr(ma, b_tpl)
    sum_b2 = _xcorr(ma, b_tpl * b_tpl)
    sum_ab = _xcorr(a_img, b_tpl)

    base_n = float((m1[pad_px : hh - pad_px, pad_px : ww - pad_px] & m2).sum())
    min_n = max(400.0, 0.25 * base_n)
    n_safe = np.maximum(n_valid, 1.0)
    num = sum_ab - (sum_a * sum_b) / n_safe
    var_a = np.maximum(sum_a2 - (sum_a * sum_a) / n_safe, 0.0)
    var_b = np.maximum(sum_b2 - (sum_b * sum_b) / n_safe, 0.0)
    den = np.sqrt(var_a * var_b)
    return np.where((n_valid >= min_n) & (den > 1e-6), num / np.maximum(den, 1e-6), -1.0).astype(np.float32)


def check_adjacent_overlaps(sheet_tifs: list[tuple[int, Path, int]]) -> list[dict[str, Any]]:
    """Measure translation offset between EVERY consecutive sheet pair `(i, i+1)`:
      - Reprojects cross-zone pairs (`epsg1 != epsg2`) in memory via `gdal.Warp`.
      - Uses signed blue water excess `clip(B - R, 0, 100)` (immune to red labels!).
      - Searches `±65 px (±260 m)` so 222 m datum jumps never clip at ±160 m.
      - ALWAYS emits a row for every consecutive pair — disjoint pairs get `status='DISJOINT'` + `gap_km`!
    """
    rows = []
    for i in range(len(sheet_tifs) - 1):
        s1, p1, epsg1 = sheet_tifs[i]
        s2, p2, epsg2 = sheet_tifs[i + 1]
        ds1 = gdal.Open(str(p1))
        ds2_raw = gdal.Open(str(p2))
        if epsg1 != epsg2:
            ds2 = gdal.Warp("", ds2_raw, format="MEM", dstSRS=f"EPSG:{epsg1}", xRes=4.0, yRes=4.0, resampleAlg="bilinear")
            ds2_raw = None
        else:
            ds2 = ds2_raw

        gt1, gt2 = ds1.GetGeoTransform(), ds2.GetGeoTransform()
        b1 = (gt1[0], gt1[3] + ds1.RasterYSize * gt1[5], gt1[0] + ds1.RasterXSize * gt1[1], gt1[3])
        b2 = (gt2[0], gt2[3] + ds2.RasterYSize * gt2[5], gt2[0] + ds2.RasterXSize * gt2[1], gt2[3])
        ox0, oy0, ox1, oy1 = max(b1[0], b2[0]), max(b1[1], b2[1]), min(b1[2], b2[2]), min(b1[3], b2[3])

        # Exact polygon-to-polygon gap distance if disjoint!
        if ox1 - ox0 < 400 or oy1 - oy0 < 400:
            gap_x = max(0.0, max(b1[0] - b2[2], b2[0] - b1[2]))
            gap_y = max(0.0, max(b1[1] - b2[3], b2[1] - b1[3]))
            gap_km = round(math.hypot(gap_x, gap_y) / 1000.0, 2)
            ds1 = ds2 = None
            rows.append(
                {
                    "sheet_a": s1,
                    "sheet_b": s2,
                    "status": "DISJOINT" if gap_km > 0.2 else "LOW_OVERLAP",
                    "cross_zone": epsg1 != epsg2,
                    "overlap_km2": 0.0,
                    "gap_km": gap_km,
                    "dx_m": "",
                    "dy_m": "",
                    "offset_m": "",
                    "response": "",
                }
            )
            continue

        m = abs(gt1[1])  # 4.0 m/px
        w = int(round((ox1 - ox0) / m))
        h = int(round((oy1 - oy0) / m))

        def read_crop(ds, gt):
            cx0 = max(0, int(round((ox0 - gt[0]) / m)))
            cy0 = max(0, int(round((gt[3] - oy1) / m)))
            cw = min(w, ds.RasterXSize - cx0)
            ch = min(h, ds.RasterYSize - cy0)
            arr = np.stack([ds.GetRasterBand(k).ReadAsArray(cx0, cy0, cw, ch) for k in (1, 2, 3)], axis=2)
            a = ds.GetRasterBand(4).ReadAsArray(cx0, cy0, cw, ch) > 128
            return arr, a

        rgb1, a1 = read_crop(ds1, gt1)
        rgb2, a2 = read_crop(ds2, gt2)
        ds1 = ds2 = None
        hh = min(rgb1.shape[0], rgb2.shape[0])
        ww = min(rgb1.shape[1], rgb2.shape[1])
        rgb1, a1 = rgb1[:hh, :ww], a1[:hh, :ww]
        rgb2, a2 = rgb2[:hh, :ww], a2[:hh, :ww]
        valid = a1 & a2
        ov_km2 = round(float(valid.sum() * m * m / 1e6), 2)
        if valid.mean() < 0.08 or min(hh, ww) < 40:
            rows.append(
                {
                    "sheet_a": s1,
                    "sheet_b": s2,
                    "status": "LOW_OVERLAP",
                    "cross_zone": epsg1 != epsg2,
                    "overlap_km2": ov_km2,
                    "gap_km": 0.0,
                    "dx_m": "",
                    "dy_m": "",
                    "offset_m": "",
                    "response": "",
                }
            )
            continue

        # Signed blue water excess (±65 px = ±260 m search window!)
        pad_px = min(65, min(hh, ww) // 4)
        if pad_px < 8:
            rows.append(
                {
                    "sheet_a": s1,
                    "sheet_b": s2,
                    "status": "LOW_OVERLAP",
                    "cross_zone": epsg1 != epsg2,
                    "overlap_km2": ov_km2,
                    "gap_km": 0.0,
                    "dx_m": "",
                    "dy_m": "",
                    "offset_m": "",
                    "response": "",
                }
            )
            continue

        f1 = _signed_blue_water_feature(rgb1)
        f2 = _signed_blue_water_feature(rgb2)
        tpl_valid = valid[pad_px : hh - pad_px, pad_px : ww - pad_px]
        if (
            not tpl_valid.any()
            or float(np.std(f2[pad_px : hh - pad_px, pad_px : ww - pad_px][tpl_valid])) < 0.3
            or float(np.std(f1[valid])) < 0.3
        ):
            # Sparse-water mountain overlap: fall back to neutral contour luminance
            f1 = cv2.GaussianBlur(255.0 - rgb1.astype(np.float32).mean(axis=2), (0, 0), 1.5)
            f2 = cv2.GaussianBlur(255.0 - rgb2.astype(np.float32).mean(axis=2), (0, 0), 1.5)

        # Use exact both-sides-valid masked Pearson NCC when either sheet has invalid border wedges
        # (e.g. tilted cross-zone reprojections like Petawawa s06-s07 and De Pas s04-s05).
        if not (a1.all() and a2.all()):
            ncc = _masked_ncc(f1, a1, f2, a2, pad_px)
        else:
            tpl = f2[pad_px : hh - pad_px, pad_px : ww - pad_px]
            ncc = cv2.matchTemplate(f1, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(ncc)
        px, py = max_loc
        dx_px = float(px - pad_px)
        dy_px = float(py - pad_px)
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
        dx_m, dy_m = float(dx_px * m), float(-dy_px * m)
        off_m = round(math.hypot(dx_m, dy_m), 1)
        rows.append(
            {
                "sheet_a": s1,
                "sheet_b": s2,
                "status": "HIGH_OFFSET" if off_m > 25.0 else "OK",
                "cross_zone": epsg1 != epsg2,
                "overlap_km2": ov_km2,
                "gap_km": 0.0,
                "dx_m": round(dx_m, 1),
                "dy_m": round(dy_m, 1),
                "offset_m": off_m,
                "response": round(float(max_val), 3),
            }
        )
    return rows


def georef_guide(guide_slug: str, pdf_path: Path | None = None, render_overlays: bool = True) -> dict[str, Any]:
    gdir = GUIDES_DIR / guide_slug
    manifest = json.loads((gdir / "manifest.json").read_text(encoding="utf-8"))
    if pdf_path is None:
        pdf_path = get_allmaps_dir() / manifest["catalog_row"]["file"]

    search_bbox = compute_guide_search_bbox(manifest)
    grid_color = manifest.get("grid_color") or "auto"
    grid_mode = grid_color if grid_color in ("black", "blue", "grey", "red") else "auto"
    grid_spacing_m = float(manifest.get("grid_spacing_m") or 1000.0)
    datum_hint = (manifest.get("datum_hint") or "unknown").upper()
    datums = ("NAD83", "NAD27")
    if datum_hint in ("NAD83", "NAD27"):
        preferred_datum: str | None = datum_hint
    elif datum_hint in ("WGS84", "WGS1984", "WGS84_RELABELLED_NAD27"):
        preferred_datum = "NAD83"
    else:
        preferred_datum = None

    sheet_pages = [pr["page"] for pr in manifest["page_roles"] if pr["role"] == "river_sheet"]
    out_georef = gdir / "georef"
    out_georef.mkdir(parents=True, exist_ok=True)
    cache_georef = get_cache_dir() / "georef" / guide_slug
    cache_georef.mkdir(parents=True, exist_ok=True)
    verify_dir = cache_georef / "verify"

    # Delete stale verification overlays whenever --no-overlays is passed (fixes Petawawa stale Z18 bug!)
    if not render_overlays and verify_dir.exists():
        for stale in verify_dir.glob("sheet*.jpg"):
            stale.unlink(missing_ok=True)

    print(f"[{guide_slug}] Georeferencing {len(sheet_pages)} river sheets; bbox={tuple(round(x, 3) for x in search_bbox)}")

    sheet_records = []
    sheet_tifs: list[tuple[int, Path, int]] = []
    footprints = []
    prev_locked_center: tuple[float, float, int] | None = None

    span_lon = search_bbox[2] - search_bbox[0]
    span_lat = search_bbox[3] - search_bbox[1]
    coarse_m_per_px = 40.0 if (span_lat > 2.5 or span_lon > 3.5) else 20.0

    for idx, pno in enumerate(sheet_pages, start=1):
        rgb, px2pt, img_meta = extract_page_base_image(pdf_path, pno)
        grid = detect_grid(rgb, mode=grid_mode)
        if not grid.get("ok"):
            grid = detect_grid(rgb, mode="auto")
        if not grid.get("ok"):
            print(f"  FAIL sheet {idx:02d} (p{pno}): grid detection failed: {grid.get('errors')}")
            sheet_records.append({"sheet": idx, "page": pno, "ok": False, "quarantine_reason": "grid_detect_failed"})
            continue

        save_grid_preview(rgb, grid, str(cache_georef / f"sheet{idx:02d}_grid.jpg"))
        match = match_gridded_sheet_to_water(
            rgb,
            grid,
            search_bbox_lonlat=search_bbox,
            rotations=(0, 90, 180, 270),
            datums=datums,
            preferred_datum=preferred_datum,
            datum_override_margin=0.06,
            grid_spacing_m=grid_spacing_m,
            m_per_px=coarse_m_per_px,
            fine_m_per_px=12.0,
            prev_center_utm=prev_locked_center,
        )
        if not match.get("ok"):
            print(f"  FAIL sheet {idx:02d} (p{pno}): water match failed")
            sheet_records.append({"sheet": idx, "page": pno, "ok": False, "quarantine_reason": "water_match_failed"})
            continue

        best = match["best"]
        px2utm = list(match["px2utm_nad83"])
        epsg = int(best["epsg_nad83"])
        frame_px = sheet_frame_corners_px(grid)
        georef_method = "grid_lattice_1to50k_match"
        subgrid_shift = [0.0, 0.0]
        seam_split = None
        fit_rms_m = float(match["fit_rms_m"])

        # Post-warp unclamped (±140 m) 4-quadrant 1:50k Toporama ground-truth check!
        qv = verify_sheet_alignment_quadrants(rgb, px2utm, frame_px, epsg, m_per_px=6.0, max_search_m=140.0)

        # Case 1: Genuine internal paste seam (high grid RMS > 6.0 m OR large quadrant divergence > 48 m, e.g. Aigle s01!)
        # Never split a crisp single-plate scan (`rms < 5 m` & `spread < 48 m`)!
        if fit_rms_m > 6.0 or (qv.get("ok") and qv["quad_spread_m"] > 48.0):
            cand_split = try_piecewise_seam_split(rgb, grid, best, frame_px, grid_spacing_m=grid_spacing_m)
            if cand_split and cand_split.get("verify_after", {}).get("ok"):
                va = cand_split["verify_after"]
                old_max = qv["quad_max_offset_m"] if qv.get("ok") else 999.0
                if va["quad_max_offset_m"] < old_max - 12.0 and (
                    cand_split["split_rms_m"] < 0.70 * fit_rms_m or (qv.get("quad_spread_m", 0.0) > 48.0 and va["quad_max_offset_m"] <= 28.0)
                ):
                    pt_seam = aff_apply(
                        px2pt,
                        float(cand_split["coord_px"]) if cand_split["axis"] == "x" else 0.0,
                        float(cand_split["coord_px"]) if cand_split["axis"] == "y" else 0.0,
                    )
                    seam_split = {
                        "axis": cand_split["axis"],
                        "coord_px": cand_split["coord_px"],
                        "coord_pt": round(float(pt_seam[1] if cand_split["axis"] == "y" else pt_seam[0]), 3),
                        "split_rms_m": cand_split["split_rms_m"],
                        "px2utm_lo": cand_split["px2utm_lo"],
                        "px2utm_hi": cand_split["px2utm_hi"],
                        "pt2utm_lo": aff_compose(cand_split["px2utm_lo"], aff_invert(px2pt)),
                        "pt2utm_hi": aff_compose(cand_split["px2utm_hi"], aff_invert(px2pt)),
                        "px2utm_lo_shift_m": cand_split["px2utm_lo_shift_m"],
                        "px2utm_hi_shift_m": cand_split["px2utm_hi_shift_m"],
                    }
                    px2utm = list(cand_split["px2utm_lo"])
                    fit_rms_m = float(cand_split["split_rms_m"])
                    qv = va
                    georef_method = "grid_lattice_piecewise_seam_split"

        # Case 2: Coherent vintage NAD27 / mis-calibrated red-grid whole-sheet shift (18..95 m for NAD27,
        # 24..95 m for NAD83 so clean NAD83 sheets stay anchored on exact integer-km UTM grid!)
        min_subgrid_m = 18.0 if best["datum"] == "NAD27" else 24.0
        if (
            seam_split is None
            and qv.get("ok")
            and qv["whole_ncc"] >= 0.25
            and qv["quad_spread_m"] <= 55.0
            and min_subgrid_m <= qv["whole_offset_m"] <= 95.0
        ):
            cand_px2utm = list(px2utm)
            cand_px2utm[4] = float(cand_px2utm[4]) + float(qv["whole_dx_m"])
            cand_px2utm[5] = float(cand_px2utm[5]) + float(qv["whole_dy_m"])
            qv_ref = verify_sheet_alignment_quadrants(rgb, cand_px2utm, frame_px, epsg, m_per_px=6.0, max_search_m=140.0)
            if (
                qv_ref.get("ok")
                and qv_ref["whole_offset_m"] <= 0.55 * qv["whole_offset_m"]
                and qv_ref["quad_max_offset_m"] < qv["quad_max_offset_m"] - 5.0
            ):
                subgrid_shift = [round(float(qv["whole_dx_m"]), 1), round(float(qv["whole_dy_m"]), 1)]
                px2utm = cand_px2utm
                qv = qv_ref
                georef_method = "grid_lattice_subgrid_refined"

        # Fail-loud quarantine gate calibrated to NRCan 1:50k NTS accuracy (±25 m CMAS, ±38 m CE90):
        # NEVER silently stamps ok=True on bad locks, shifted vintage plates, or catastrophic jumps!
        q_reasons: list[str] = []
        internal_seam = bool(qv.get("ok") and qv["quad_spread_m"] > 42.0)
        whole_off = float(qv["whole_offset_m"]) if qv.get("ok") else 999.0
        quad_med = float(qv.get("quad_median_offset_m", whole_off)) if qv.get("ok") else 999.0
        quad_max = float(qv["quad_max_offset_m"]) if qv.get("ok") else 999.0
        quad_spread = float(qv["quad_spread_m"]) if qv.get("ok") else 0.0
        whole_ncc = float(qv["whole_ncc"]) if qv.get("ok") else 0.0
        chain_jump = best.get("chain_jump_km")

        if fit_rms_m > 12.0:
            q_reasons.append(f"rms={fit_rms_m:.1f}m>12m")
        if whole_ncc < 0.18:
            q_reasons.append(f"verify_ncc={whole_ncc:.2f}<0.18")
        if whole_off > 22.0:
            q_reasons.append(f"whole_offset={whole_off:.1f}m>22m")
        if quad_med > 28.0:
            q_reasons.append(f"quad_med_offset={quad_med:.1f}m>28m")
        if quad_max > 42.0:
            q_reasons.append(f"quad_max_offset={quad_max:.1f}m>42m")
        if match["margin_over_second"] < 0.03 and whole_ncc < 0.35:
            q_reasons.append(f"low_margin={match['margin_over_second']:.3f}")
        if chain_jump is not None and float(chain_jump) > 35.0:
            q_reasons.append(f"chain_jump={chain_jump:.1f}km>35km")

        sheet_ok = len(q_reasons) == 0
        quarantine_reason = ";".join(q_reasons)

        pt2utm = aff_compose(px2utm, aff_invert(px2pt))
        if seam_split is not None:
            # Frame corners from combined seam halves
            frame_utm = []
            c_px = float(seam_split["coord_px"])
            for fx, fy in frame_px:
                use_hi = (fy >= c_px) if seam_split["axis"] == "y" else (fx >= c_px)
                aff_use = seam_split["px2utm_hi"] if use_hi else seam_split["px2utm_lo"]
                frame_utm.append(list(aff_apply(aff_use, fx, fy)))
        else:
            frame_utm = [list(aff_apply(px2utm, x, y)) for x, y in frame_px]

        tr_ll = Transformer.from_crs(epsg, 4326, always_xy=True)
        frame_ll = [list(tr_ll.transform(e, n)) for e, n in frame_utm]
        cx_ll = sum(p[0] for p in frame_ll) / 4.0
        cy_ll = sum(p[1] for p in frame_ll) / 4.0
        cx_utm = sum(p[0] for p in frame_utm) / 4.0
        cy_utm = sum(p[1] for p in frame_utm) / 4.0
        if sheet_ok:
            prev_locked_center = (cx_utm, cy_utm, int(best["utm_zone"]))

        rec: dict[str, Any] = {
            "guide_slug": guide_slug,
            "sheet": idx,
            "page": pno,
            "ok": sheet_ok,
            "quarantine_reason": quarantine_reason,
            "georef_method": georef_method,
            "grid_mode": grid["mode"],
            "grid_tilt_deg": grid["tilt_deg"],
            "grid_spacing_px": [grid["spacing_v"], grid["spacing_h"]],
            "grid_spacing_m": grid_spacing_m,
            "datum_detected": best["datum"],
            "utm_zone": best["utm_zone"],
            "epsg": epsg,
            "rotation_deg": best["rotation_deg"],
            "width": img_meta["width"],
            "height": img_meta["height"],
            "dpi": img_meta["dpi"],
            "image_source": img_meta.get("source", "embedded_raster"),
            "page_rotation_orig": img_meta.get("page_rotation_orig", 0),
            "flipped_v": img_meta["flipped_v"],
            "flipped_h": img_meta["flipped_h"],
            "px2pt": px2pt,
            "px2utm": px2utm,
            "pt2utm": pt2utm,
            "seam_split": seam_split,
            "subgrid_shift_m": subgrid_shift,
            "n_crossings": match["n_crossings"],
            "fit_rms_m": round(fit_rms_m, 2),
            "fit_max_m": match["fit_max_m"],
            "water_score": best["score"],
            "water_margin": match["margin_over_second"],
            "water_residual_m": [best["water_residual_e_m"], best["water_residual_n_m"]],
            "verify_whole_offset_m": whole_off,
            "verify_quad_max_offset_m": quad_max,
            "verify_quad_spread_m": quad_spread,
            "verify_whole_ncc": whole_ncc,
            "verify_quads": qv.get("quads", []),
            "internal_map_seam": internal_seam,
            "chain_jump_km": chain_jump,
            "origin_native_m": [best["origin_e_native"], best["origin_n_native"]],
            "nts": lonlat_to_nts(cx_ll, cy_ll),
            "frame_px": [list(p) for p in frame_px],
            "frame_utm": frame_utm,
            "frame_lonlat": frame_ll,
        }
        (out_georef / f"sheet{idx:02d}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")

        tif_path = cache_georef / f"sheet{idx:02d}.tif"
        warp_sheet_geotiff(rgb, px2utm, frame_px, epsg, tif_path, pixel_m=4.0, seam_split=seam_split)
        sheet_tifs.append((idx, tif_path, epsg))

        if render_overlays:
            tag_st = "OK" if sheet_ok else f"QUARANTINE({quarantine_reason})"
            summary = (
                f"{tag_st} | p{pno} {best['datum']} Z{best['utm_zone']} rot={best['rotation_deg']}° "
                f"rms={fit_rms_m:.1f}m score={best['score']:.2f}(+{match['margin_over_second']:.2f}) "
                f"qmax={quad_max:.1f}m"
            )
            render_verify_overlay(
                tif_path, epsg, f"Sheet {idx:02d}", summary,
                verify_dir / f"sheet{idx:02d}_overlay.jpg", quad_info=qv,
            )

        footprints.append(
            {
                "sheet": idx,
                "page": pno,
                "ok": sheet_ok,
                "quarantine_reason": quarantine_reason,
                "guide_slug": guide_slug,
                "crs_epsg": epsg,
                "datum": best["datum"],
                "rotation_deg": best["rotation_deg"],
                "rms_m": round(fit_rms_m, 2),
                "water_score": best["score"],
                "water_margin": match["margin_over_second"],
                "quad_max_offset_m": quad_max,
                "internal_map_seam": internal_seam,
                "nts": rec["nts"],
                "geometry": Polygon(frame_ll),
            }
        )
        sheet_records.append(rec)
        st_lbl = "OK  " if sheet_ok else "QUAR"
        extra = f" [{quarantine_reason}]" if quarantine_reason else (f" [subgrid {subgrid_shift}]" if any(subgrid_shift) else (" [seam_split]" if seam_split else ""))
        print(
            f"  {st_lbl} sheet {idx:02d} (p{pno:2d}): {best['datum']} Z{best['utm_zone']} rot={best['rotation_deg']:3d}° "
            f"rms={fit_rms_m:4.2f}m score={best['score']:.3f}(+{match['margin_over_second']:.3f}) "
            f"qmax={quad_max:4.1f}m(spr={quad_spread:4.1f}m) nts={rec['nts']}{extra}"
        )

    out_dir = gdir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    if footprints:
        gdf = gpd.GeoDataFrame(footprints, crs="EPSG:4326")
        write_rfc7946_geojson(gdf, out_dir / "sheets.geojson")

    overlaps = check_adjacent_overlaps(sheet_tifs)
    with open(out_georef / "overlaps.csv", "w", newline="", encoding="utf-8") as f:
        fieldnames = ["sheet_a", "sheet_b", "status", "cross_zone", "overlap_km2", "gap_km", "dx_m", "dy_m", "offset_m", "response"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(overlaps)

    with open(out_georef / "checks.csv", "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "sheet", "page", "ok", "quarantine_reason", "georef_method", "datum_detected", "utm_zone",
            "rotation_deg", "n_crossings", "fit_rms_m", "water_score", "water_margin",
            "verify_whole_offset_m", "verify_quad_max_offset_m", "verify_quad_spread_m",
            "verify_whole_ncc", "internal_map_seam", "chain_jump_km", "nts",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(sheet_records)

    print(f"Overlap checks ({len(overlaps)} consecutive pairs):")
    for ov in overlaps:
        if ov["status"] in ("DISJOINT", "LOW_OVERLAP"):
            print(f"  s{ov['sheet_a']:02d}-s{ov['sheet_b']:02d}: {ov['status']} gap={ov['gap_km']} km area={ov['overlap_km2']} km²")
        else:
            print(f"  s{ov['sheet_a']:02d}-s{ov['sheet_b']:02d}: {ov['status']} offset={ov['offset_m']:5.1f} m (dx={ov['dx_m']:+.1f}, dy={ov['dy_m']:+.1f}) area={ov['overlap_km2']} km²")

    return {"sheets": len(sheet_records), "ok": sum(1 for r in sheet_records if r.get("ok")), "overlaps": overlaps}


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 1 georeferencing pipeline for a triaged guide.")
    ap.add_argument("--guide", required=True, help="Guide slug under guides/")
    ap.add_argument("--no-overlays", action="store_true")
    args = ap.parse_args()
    georef_guide(args.guide, render_overlays=not args.no_overlays)


if __name__ == "__main__":
    main()
