"""Generalized Stage 1 georeferencing pipeline for gridded river map guides.

Usage:
  .venv/bin/python -m rivermaps.georef.pipeline --guide riviere-bonaventure-bernard-goutier-2021

For every river_sheet listed in guides/<slug>/manifest.json:
  1. Extracts clean base map image in exact page orientation (`pdf_image.py`) with `px2pt`.
  2. Detects UTM grid lines & optional frame (`grid_detector.py`).
  3. Automatically registers integer-km origin, rotation, and datum (NAD83 vs NAD27)
     against Canada Toporama hydrography (`water_match.py`).
  4. Writes lightweight `guides/<slug>/georef/sheetNN.json` + `guides/<slug>/outputs/sheets.geojson`.
  5. Warps north-up 4 m GeoTIFF (`data_cache/georef/<slug>/sheetNN.tif`) clipped cleanly to frame.
  6. Runs sheet-to-sheet overlap check (with grid lines masked!) and renders 50% opacity
     satellite + cyan hydrography verification overlays (`data_cache/georef/<slug>/verify/`)
     for blind Neon XHigh Georef QA (`prompts/georef_agent.md` Mode C).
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

from ..config import GUIDES_DIR, get_allmaps_dir, get_cache_dir
from ..hydro.imagery import Scene
from ..hydro.toporama import fetch_toporama_layer, lookup_geoname, toporama_water_mask
from .affine import aff_apply, aff_compose, aff_invert, lonlat_to_nts, nts_to_bbox
from .grid_detector import crossing_px, detect_grid, save_grid_preview
from .pdf_image import extract_page_base_image
from .water_match import match_gridded_sheet_to_water

gdal.UseExceptions()
gdal.PushErrorHandler("CPLQuietErrorHandler")


def compute_guide_search_bbox(manifest: dict[str, Any]) -> tuple[float, float, float, float]:
    """Derive WGS84 search bbox from manifest NTS sheets, falling back to GeoNames landmarks."""
    boxes = []
    for raw in manifest.get("nts_sheets") or []:
        # Handle combined codes like '22A11-12' or '22A/06'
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
        # Pad by ~18 km (0.25 deg lon, 0.15 deg lat) because guide intro pages often omit
        # an edge NTS sheet at the river's mouth or headwaters (e.g. Assemetquagan 22B/03, Godbout 22J/04)!
        return (
            min(b[0] for b in boxes) - 0.25,
            min(b[1] for b in boxes) - 0.15,
            max(b[2] for b in boxes) + 0.25,
            max(b[3] for b in boxes) + 0.15,
        )

    # Fallback: resolve named_landmarks via CGNDB GeoNames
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
    # Fallback: full image border inset 2 px
    return [(2.0, 2.0), (W - 2.0, 2.0), (W - 2.0, H - 2.0), (2.0, H - 2.0)]


def warp_sheet_geotiff(
    rgb: np.ndarray,
    px2utm: list[float],
    frame_px: list[tuple[float, float]],
    epsg: int,
    out_tif: Path,
    pixel_m: float = 4.0,
) -> tuple[float, float, float, float]:
    """Warp oriented sheet RGB into north-up JPEG-compressed GeoTIFF clipped to frame_px."""
    H, W = rgb.shape[:2]
    corners_utm = [aff_apply(px2utm, x, y) for x, y in frame_px]
    e_min = math.floor(min(c[0] for c in corners_utm) / pixel_m) * pixel_m
    e_max = math.ceil(max(c[0] for c in corners_utm) / pixel_m) * pixel_m
    n_min = math.floor(min(c[1] for c in corners_utm) / pixel_m) * pixel_m
    n_max = math.ceil(max(c[1] for c in corners_utm) / pixel_m) * pixel_m
    out_w = int(round((e_max - e_min) / pixel_m))
    out_h = int(round((n_max - n_min) / pixel_m))

    # Build inverse mapping: output pixel (col, row) -> UTM (E, N) -> source (x, y)
    utm2px = aff_invert(px2utm)
    # Forward mapping source (x, y) -> output (col, row):
    a, b, c, d, e, f = px2utm
    M = np.array(
        [
            [a / pixel_m, c / pixel_m, (e - e_min) / pixel_m],
            [-b / pixel_m, -d / pixel_m, (n_max - f) / pixel_m],
        ],
        dtype=np.float32,
    )
    warped = cv2.warpAffine(rgb, M, (out_w, out_h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))

    # Build clean polygon mask from frame_px mapped to output pixels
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
) -> None:
    """Render 50% opacity warped sheet over ESRI satellite + bright cyan Toporama hydrography."""
    ds = gdal.Open(str(tif_path))
    gt = ds.GetGeoTransform()
    w, h = ds.RasterXSize, ds.RasterYSize
    x0, y1 = gt[0], gt[3]
    x1, y0 = x0 + w * gt[1], y1 + h * gt[5]
    sheet_rgb = np.stack([ds.GetRasterBand(i).ReadAsArray() for i in (1, 2, 3)], axis=2)
    alpha = ds.GetRasterBand(4).ReadAsArray() > 128
    ds = None

    # Downsample to ~1100 px max dimension for fast, crisp review
    scale = min(1.0, 1100.0 / max(w, h))
    rw, rh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
    m_per_px = (x1 - x0) / rw
    sheet_s = cv2.resize(sheet_rgb, (rw, rh), interpolation=cv2.INTER_AREA)
    alpha_s = cv2.resize(alpha.astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST) > 0

    # Fetch satellite scene over exact same UTM bounds (zoom 14/15 fast for whole-sheet overlay)
    zoom = 14 if (x1 - x0) > 6000 else 15
    sat = Scene(x0, y0, x1, y1, epsg=epsg, m_per_px=m_per_px, zoom=zoom).rgb
    sat_s = cv2.resize(sat, (rw, rh), interpolation=cv2.INTER_AREA)

    # Fetch Toporama hydrography edges in bright cyan as independent vector shoreline witness!
    hydro_rgb, _, _ = fetch_toporama_layer((x0, y0, x1, y1), epsg=epsg, m_per_px=max(10.0, m_per_px), layers="hydrography")
    hydro_w = toporama_water_mask(hydro_rgb)
    hydro_s = cv2.resize(hydro_w, (rw, rh), interpolation=cv2.INTER_NEAREST) > 0.3
    # Extract crisp 1-2 px hydrography outlines
    edges = cv2.Canny((hydro_s.astype(np.uint8) * 255), 50, 150) > 0
    edges = cv2.dilate(edges.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0

    blend = sat_s.copy()
    blend[alpha_s] = (0.50 * sheet_s[alpha_s] + 0.50 * sat_s[alpha_s]).astype(np.uint8)
    # Draw crisp cyan hydrography coastlines over blended overlay
    blend[edges] = np.array([0, 255, 255], dtype=np.uint8)

    # Add top header bar
    bar_h = 34
    canvas = np.zeros((rh + bar_h, rw, 3), dtype=np.uint8)
    canvas[bar_h:] = blend
    im = Image.fromarray(canvas)
    dr = ImageDraw.Draw(im)
    dr.text((10, 9), f"{sheet_label} | {meta_summary} | Cyan = Toporama hydrography", fill=(255, 255, 100))
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_jpg, quality=85)


def check_adjacent_overlaps(sheet_tifs: list[tuple[int, Path, int]]) -> list[dict[str, Any]]:
    """Measure translation offset between overlapping warped GeoTIFFs (masking out black/blue grid lines!)."""
    rows = []
    for i in range(len(sheet_tifs) - 1):
        s1, p1, epsg1 = sheet_tifs[i]
        s2, p2, epsg2 = sheet_tifs[i + 1]
        if epsg1 != epsg2:
            continue
        ds1, ds2 = gdal.Open(str(p1)), gdal.Open(str(p2))
        gt1, gt2 = ds1.GetGeoTransform(), ds2.GetGeoTransform()
        b1 = (gt1[0], gt1[3] + ds1.RasterYSize * gt1[5], gt1[0] + ds1.RasterXSize * gt1[1], gt1[3])
        b2 = (gt2[0], gt2[3] + ds2.RasterYSize * gt2[5], gt2[0] + ds2.RasterXSize * gt2[1], gt2[3])
        ox0, oy0, ox1, oy1 = max(b1[0], b2[0]), max(b1[1], b2[1]), min(b1[2], b2[2]), min(b1[3], b2[3])
        if ox1 - ox0 < 400 or oy1 - oy0 < 400:
            ds1 = ds2 = None
            continue
        m = gt1[1]  # 4.0 m/px
        w = int(round((ox1 - ox0) / m))
        h = int(round((oy1 - oy0) / m))

        def read_crop(ds, gt):
            cx0 = int(round((ox0 - gt[0]) / m))
            cy0 = int(round((gt[3] - oy1) / m))
            arr = np.stack([ds.GetRasterBand(k).ReadAsArray(cx0, cy0, w, h) for k in (1, 2, 3)], axis=2)
            a = ds.GetRasterBand(4).ReadAsArray(cx0, cy0, w, h) > 128
            return arr, a

        rgb1, a1 = read_crop(ds1, gt1)
        rgb2, a2 = read_crop(ds2, gt2)
        ds1 = ds2 = None
        valid = a1 & a2
        if valid.mean() < 0.15:
            continue

        # Mask out regular neutral grid lines by matching BLUE WATER + CONTOUR chroma (|R - B|),
        # using normalized cross-correlation over a ±40 px (±160 m) search window (no FFT wrap-around!)
        def feature_map(rgb):
            f = rgb.astype(np.float32)
            chroma = np.abs(f[:, :, 0] - f[:, :, 2])
            return cv2.GaussianBlur(chroma, (0, 0), 1.5)

        pad_px = min(40, min(h, w) // 5)
        if pad_px < 8:
            continue
        f1 = feature_map(rgb1)
        f2 = feature_map(rgb2)
        tpl = f2[pad_px : h - pad_px, pad_px : w - pad_px]
        ncc = cv2.matchTemplate(f1, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(ncc)
        # Sub-pixel quadratic refinement around peak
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
        rows.append(
            {
                "sheet_a": s1,
                "sheet_b": s2,
                "overlap_km2": round(float(valid.sum() * m * m / 1e6), 2),
                "dx_m": round(dx_m, 1),
                "dy_m": round(dy_m, 1),
                "offset_m": round(math.hypot(dx_m, dy_m), 1),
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

    print(f"[{guide_slug}] Georeferencing {len(sheet_pages)} river sheets; bbox={tuple(round(x, 3) for x in search_bbox)}")

    sheet_records = []
    sheet_tifs: list[tuple[int, Path, int]] = []
    footprints = []

    for idx, pno in enumerate(sheet_pages, start=1):
        rgb, px2pt, img_meta = extract_page_base_image(pdf_path, pno)
        grid = detect_grid(rgb, mode=grid_mode)
        if not grid.get("ok"):
            grid = detect_grid(rgb, mode="auto")
        if not grid.get("ok"):
            print(f"  FAIL sheet {idx:02d} (p{pno}): grid detection failed: {grid.get('errors')}")
            sheet_records.append({"sheet": idx, "page": pno, "ok": False, "error": "grid_detect_failed"})
            continue

        save_grid_preview(rgb, grid, str(cache_georef / f"sheet{idx:02d}_grid.jpg"))
        # Use 40 m/px on giant (>250 km) northern expedition corridors so FFT/NCC runs ~16x faster
        # (integer-km spacing is still 25 px at 40 m/px, well above sub-km phase!)
        span_lon = search_bbox[2] - search_bbox[0]
        span_lat = search_bbox[3] - search_bbox[1]
        match_m_per_px = 40.0 if (span_lat > 2.5 or span_lon > 3.5) else 20.0
        match = match_gridded_sheet_to_water(
            rgb,
            grid,
            search_bbox_lonlat=search_bbox,
            rotations=(0, 90, 180, 270),
            datums=datums,
            preferred_datum=preferred_datum,
            grid_spacing_m=grid_spacing_m,
            m_per_px=match_m_per_px,
        )
        if not match.get("ok"):
            print(f"  FAIL sheet {idx:02d} (p{pno}): water match failed")
            sheet_records.append({"sheet": idx, "page": pno, "ok": False, "error": "water_match_failed"})
            continue

        best = match["best"]
        px2utm = match["px2utm_nad83"]
        pt2utm = aff_compose(px2utm, aff_invert(px2pt))
        epsg = int(best["epsg_nad83"])
        frame_px = sheet_frame_corners_px(grid)
        frame_utm = [list(aff_apply(px2utm, x, y)) for x, y in frame_px]
        tr_ll = Transformer.from_crs(epsg, 4326, always_xy=True)
        frame_ll = [list(tr_ll.transform(e, n)) for e, n in frame_utm]
        cx_ll = sum(p[0] for p in frame_ll) / 4.0
        cy_ll = sum(p[1] for p in frame_ll) / 4.0

        rec = {
            "guide_slug": guide_slug,
            "sheet": idx,
            "page": pno,
            "ok": True,
            "georef_method": "grid_lattice_water_match",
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
            "flipped_v": img_meta["flipped_v"],
            "flipped_h": img_meta["flipped_h"],
            "px2pt": px2pt,
            "px2utm": px2utm,
            "pt2utm": pt2utm,
            "n_crossings": match["n_crossings"],
            "fit_rms_m": match["fit_rms_m"],
            "fit_max_m": match["fit_max_m"],
            "water_score": best["score"],
            "water_margin": match["margin_over_second"],
            "water_residual_m": [best["water_residual_e_m"], best["water_residual_n_m"]],
            "origin_native_m": [best["origin_e_native"], best["origin_n_native"]],
            "nts": lonlat_to_nts(cx_ll, cy_ll),
            "frame_px": [list(p) for p in frame_px],
            "frame_utm": frame_utm,
            "frame_lonlat": frame_ll,
        }
        (out_georef / f"sheet{idx:02d}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")

        tif_path = cache_georef / f"sheet{idx:02d}.tif"
        warp_sheet_geotiff(rgb, px2utm, frame_px, epsg, tif_path, pixel_m=4.0)
        sheet_tifs.append((idx, tif_path, epsg))

        if render_overlays:
            summary = f"p{pno} {best['datum']} Z{best['utm_zone']} rot={best['rotation_deg']}° rms={match['fit_rms_m']}m score={best['score']:.2f}(+{match['margin_over_second']:.2f})"
            render_verify_overlay(tif_path, epsg, f"Sheet {idx:02d}", summary, cache_georef / "verify" / f"sheet{idx:02d}_overlay.jpg")

        footprints.append(
            {
                "sheet": idx,
                "page": pno,
                "guide_slug": guide_slug,
                "crs_epsg": epsg,
                "datum": best["datum"],
                "rotation_deg": best["rotation_deg"],
                "rms_m": match["fit_rms_m"],
                "water_score": best["score"],
                "water_margin": match["margin_over_second"],
                "nts": rec["nts"],
                "geometry": Polygon(frame_ll),
            }
        )
        sheet_records.append(rec)
        print(
            f"  OK   sheet {idx:02d} (p{pno:2d}): {best['datum']} Z{best['utm_zone']} rot={best['rotation_deg']:3d}° "
            f"rms={match['fit_rms_m']:4.2f}m ({match['n_crossings']:3d} pts) score={best['score']:.3f} (+{match['margin_over_second']:.3f}) nts={rec['nts']}"
        )

    # Save footprints GeoJSON
    out_dir = gdir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    if footprints:
        gdf = gpd.GeoDataFrame(footprints, crs="EPSG:4326")
        gdf.to_file(out_dir / "sheets.geojson", driver="GeoJSON")

    # Run sheet-to-sheet overlap check
    overlaps = check_adjacent_overlaps(sheet_tifs)
    with open(out_georef / "overlaps.csv", "w", newline="", encoding="utf-8") as f:
        fieldnames = ["sheet_a", "sheet_b", "overlap_km2", "dx_m", "dy_m", "offset_m", "response"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(overlaps)

    # Save summary checks CSV
    with open(out_georef / "checks.csv", "w", newline="", encoding="utf-8") as f:
        fieldnames = ["sheet", "page", "ok", "datum_detected", "utm_zone", "rotation_deg", "n_crossings", "fit_rms_m", "water_score", "water_margin", "nts"]
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(sheet_records)

    print(f"Overlap checks ({len(overlaps)} adjacent pairs):")
    for ov in overlaps:
        print(f"  s{ov['sheet_a']:02d}-s{ov['sheet_b']:02d}: offset={ov['offset_m']:5.1f} m (dx={ov['dx_m']:+.1f}, dy={ov['dy_m']:+.1f}) area={ov['overlap_km2']} km²")

    return {"sheets": len(sheet_records), "ok": sum(1 for r in sheet_records if r.get("ok")), "overlaps": overlaps}


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 1 georeferencing pipeline for a triaged guide.")
    ap.add_argument("--guide", required=True, help="Guide slug under guides/")
    ap.add_argument("--no-overlays", action="store_true")
    args = ap.parse_args()
    georef_guide(args.guide, render_overlays=not args.no_overlays)


if __name__ == "__main__":
    main()
