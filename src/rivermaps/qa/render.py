"""Stage 5 Visual QA Picture Renderers (fresh-directory rule enforced!).

Renders:
  1. 1.5 km paired Channel & Route-Gap Review Strips (`channel_strips/<run_tag>/`):
     Left = ESRI satellite + cyan confirmed channel + dashed yellow route_gaps + magenta rapids/POIs.
     Right = clean ESRI satellite.
     Header = exact top-left UTM (E0, N0), scale m/px, EPSG, km range (for exact `channel_via` / `insert_gap` coords!).
  2. 3-Panel + LiDAR Elevation Sparkline Rapid Review Cards (`rapid_cards/<run_tag>/`):
     Left = georeferenced annotated guide page crop (wider context + black zoom box).
     Center = ESRI satellite + magenta rapid line (ring at upstream end) + cyan channel & 50m/100m ruler + yellow leaders + orange hatches.
     Right = clean ESRI satellite + bottom 1 m HRDEM LiDAR / 2 m ArcticDEM water-surface elevation sparkline aligned to the ruler!
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from osgeo import gdal
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import LineString, Point
from shapely.ops import substring

from ..config import GUIDES_DIR, get_cache_dir
from ..hydro.imagery import Scene

gdal.UseExceptions()


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in ("/usr/share/fonts/TTF/DejaVuSans-Bold.ttf", "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def render_channel_strips(
    guide_slug: str,
    run_tag: str | None = None,
    strip_m: float = 1500.0,
    pad_m: float = 220.0,
    m_per_px: float = 2.0,
) -> dict[str, Any]:
    """Render 1.5 km paired channel + gap review strips into a fresh folder."""
    tag = run_tag or time.strftime("run_%Y%m%d_%H%M%S")
    gdir = GUIDES_DIR / guide_slug
    ann = json.loads((gdir / "annotations.json").read_text(encoding="utf-8"))
    epsg = int(ann["epsg"])
    cache_ch = get_cache_dir() / "channel" / guide_slug
    out_dir = get_cache_dir() / "qa" / guide_slug / "channel_strips" / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    gdf_segs = gpd.read_file(cache_ch / "channel_utm.gpkg", layer="channel")
    gdf_ref = gpd.read_file(cache_ch / "channel_utm.gpkg", layer="channel_full_ref")
    ref_ln: LineString = gdf_ref.geometry.iloc[0]
    gaps = gpd.read_file(gdir / "outputs" / "route_gaps.geojson").to_crs(epsg) if (gdir / "outputs" / "route_gaps.geojson").exists() else gpd.GeoDataFrame(geometry=[], crs=f"EPSG:{epsg}")
    rapids = gpd.read_file(gdir / "outputs" / "rapids.geojson").to_crs(epsg) if (gdir / "outputs" / "rapids.geojson").exists() else gpd.GeoDataFrame(geometry=[], crs=f"EPSG:{epsg}")

    f_hdr = _font(14)
    strips_meta = []
    d = 0.0
    idx = 0
    while d < ref_ln.length - 10.0:
        idx += 1
        d1 = min(ref_ln.length, d + strip_m)
        sub = substring(ref_ln, d, d1)
        if not isinstance(sub, LineString) or sub.length < 20.0:
            break
        xs = [c[0] for c in sub.coords]
        ys = [c[1] for c in sub.coords]
        bx0, by0, bx1, by1 = min(xs) - pad_m, min(ys) - pad_m, max(xs) + pad_m, max(ys) + pad_m
        # Keep reasonable max panel width ~900 px
        eff_m = max(m_per_px, max(bx1 - bx0, by1 - by0) / 880.0)
        sc = Scene(bx0, by0, bx1, by1, epsg=epsg, m_per_px=eff_m)
        clean = sc.rgb.copy()
        drawn = sc.rgb.copy()

        def draw_ln(img: np.ndarray, geom: LineString, color: tuple[int, int, int], thickness: int = 2, dashed: bool = False) -> None:
            pts = []
            for x, y in geom.coords:
                c, r = sc.to_px(x, y)
                pts.append((float(c), float(r)))
            if not dashed:
                for a, b in zip(pts[:-1], pts[1:]):
                    cv2.line(img, (int(round(a[0])), int(round(a[1]))), (int(round(b[0])), int(round(b[1]))), color, thickness, cv2.LINE_AA)
                return
            # True segmented dashed line (renders crisply even on 2-vertex route_gaps LineStrings!)
            dash_px, gap_px = 12.0, 8.0
            cycle = dash_px + gap_px
            carry = 0.0
            for a, b in zip(pts[:-1], pts[1:]):
                dx, dy = b[0] - a[0], b[1] - a[1]
                seg_len = math.hypot(dx, dy)
                if seg_len < 1e-3:
                    continue
                ux, uy = dx / seg_len, dy / seg_len
                pos = 0.0
                while pos < seg_len:
                    phase = (carry + pos) % cycle
                    if phase < dash_px:
                        step = min(dash_px - phase, seg_len - pos)
                        p1 = (int(round(a[0] + ux * pos)), int(round(a[1] + uy * pos)))
                        p2 = (int(round(a[0] + ux * (pos + step))), int(round(a[1] + uy * (pos + step))))
                        cv2.line(img, p1, p2, color, thickness, cv2.LINE_AA)
                        pos += step
                    else:
                        step = min(cycle - phase, seg_len - pos)
                        pos += step
                carry = (carry + seg_len) % cycle

        # Draw confirmed channel segments (cyan)
        for g in gdf_segs.geometry:
            if g.intersects(Point(0.5 * (bx0 + bx1), 0.5 * (by0 + by1)).buffer(max(bx1 - bx0, by1 - by0))):
                draw_ln(drawn, g, (0, 240, 255), thickness=2)
        # Draw documented route gaps (yellow dashed)
        for g in gaps.geometry:
            if isinstance(g, LineString):
                draw_ln(drawn, g, (255, 230, 0), thickness=3, dashed=True)
        # Draw rapids (magenta)
        for _, rrow in rapids.iterrows():
            g = rrow.geometry
            if isinstance(g, LineString) and g.bounds[2] >= bx0 and g.bounds[0] <= bx1 and g.bounds[3] >= by0 and g.bounds[1] <= by1:
                draw_ln(drawn, g, (255, 40, 220), thickness=3)

        H, W = drawn.shape[:2]
        sep = np.full((H, 6, 3), 40, dtype=np.uint8)
        pair = np.hstack([drawn, sep, clean])
        hdr_h = 34
        canvas = np.zeros((H + hdr_h, pair.shape[1], 3), dtype=np.uint8)
        canvas[hdr_h:] = pair
        im = Image.fromarray(canvas)
        dr = ImageDraw.Draw(im)
        dr.text(
            (10, 8),
            f"Strip {idx:03d} | km {d/1000:.2f}-{d1/1000:.2f} | EPSG:{epsg} | TL=({sc.x0:.0f},{sc.y1:.0f}) | {sc.m_per_px:.2f} m/px | panel={W}x{H}",
            fill=(255, 255, 130),
            font=f_hdr,
        )
        fname = f"strip_{idx:03d}_km{d/1000:06.2f}.jpg"
        fpath = out_dir / fname
        im.save(fpath, quality=86)
        strips_meta.append(
            {
                "strip_id": f"strip_{idx:03d}",
                "path": str(fpath),
                "km_start": round(d / 1000.0, 2),
                "km_end": round(d1 / 1000.0, 2),
                "tl_utm": [round(sc.x0, 1), round(sc.y1, 1)],
                "m_per_px": round(sc.m_per_px, 3),
                "panel_px": [W, H],
            }
        )
        d = d1

    manifest = {"guide_slug": guide_slug, "run_tag": tag, "epsg": epsg, "strips": strips_meta}
    (out_dir / "index.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[{guide_slug}] Rendered {len(strips_meta)} channel QA strips -> {out_dir}")
    return manifest


def _render_lidar_sparkline(prof: dict[str, Any] | None, width_px: int, height_px: int = 120) -> np.ndarray:
    """Render compact water-surface elevation profile sparkline for Panel 3 bottom."""
    fig = plt.figure(figsize=(width_px / 100.0, height_px / 100.0), dpi=100)
    ax = fig.add_axes([0.11, 0.24, 0.86, 0.62])
    if prof and prof.get("valid_frac", 0) > 0.2 and (prof.get("ext_elevations_m") or prof.get("elevations_m")):
        if prof.get("ext_elevations_m") and prof.get("ext_ruler_m"):
            dists = np.array(prof["ext_ruler_m"], dtype=float)
            elevs = np.array([np.nan if v is None else float(v) for v in prof["ext_elevations_m"]], dtype=float)
            ax.plot(dists, elevs, color="#0066cc", linewidth=1.6)
            bf, bt = prof.get("built_from_m"), prof.get("built_to_m")
            if bf is not None and bt is not None:
                ax.axvspan(float(bf), float(bt), color="#ff20dc", alpha=0.18)
                ax.axvline(0.0, color="#00aaaa", linestyle="--", linewidth=0.9)
            ax.set_xlabel("Ruler offset from marks 0 (m, magenta=built)", fontsize=7)
        else:
            dists = np.array(prof["distances_m"], dtype=float)
            elevs = np.array([np.nan if v is None else float(v) for v in prof["elevations_m"]], dtype=float)
            ax.plot(dists, elevs, color="#0066cc", linewidth=1.8)
            ax.set_xlabel("Distance along rapid (m, downstream ->)", fontsize=7)
        ax.fill_between(dists, np.nanmin(elevs) - 0.5, elevs, color="#cce5ff", alpha=0.35)
        ax.set_title(
            f"{prof['source']} | drop={prof['total_drop_m']}m | slope={prof['mean_slope_m_km']} m/km (max {prof['max_local_slope_m_km']})",
            fontsize=8,
            pad=3,
        )
        ax.set_ylabel("Elev (m)", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, "No high-res LiDAR/DEM profile available", ha="center", va="center", fontsize=8, color="#666")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return cv2.resize(buf, (width_px, height_px), interpolation=cv2.INTER_AREA)


def render_rapid_cards(
    guide_slug: str,
    run_tag: str | None = None,
    panel_px: int = 520,
) -> dict[str, Any]:
    """Render 3-panel + LiDAR sparkline review card for every rapid in outputs/rapids.geojson."""
    tag = run_tag or time.strftime("run_%Y%m%d_%H%M%S")
    gdir = GUIDES_DIR / guide_slug
    ann = json.loads((gdir / "annotations.json").read_text(encoding="utf-8"))
    ann_by_id = {r["id"]: r for r in ann.get("rapids") or []}
    epsg = int(ann["epsg"])
    cache_ch = get_cache_dir() / "channel" / guide_slug
    cache_georef = get_cache_dir() / "georef" / guide_slug
    out_dir = get_cache_dir() / "qa" / guide_slug / "rapid_cards" / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    rapids = gpd.read_file(gdir / "outputs" / "rapids.geojson").to_crs(epsg)
    ref_ln: LineString = gpd.read_file(cache_ch / "channel_utm.gpkg", layer="channel_full_ref").geometry.iloc[0]
    lidar_profs = json.loads((cache_ch / "lidar_profiles.json").read_text(encoding="utf-8")) if (cache_ch / "lidar_profiles.json").exists() else {}

    f_hdr = _font(14)
    f_lbl = _font(11)
    cards = []

    for _, row in rapids.iterrows():
        rid = str(row["id"])
        geom: LineString = row.geometry
        sheet = int(row["sheet"])
        raw_r = ann_by_id.get(rid, {})

        # Determine square zoom window covering rapid + 180 m margin (min 400 m span)
        minx, miny, maxx, maxy = geom.bounds
        cx, cy = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
        span = max(420.0, max(maxx - minx, maxy - miny) + 320.0)
        half = 0.5 * span
        x0, y0, x1, y1 = cx - half, cy - half, cx + half, cy + half
        m_px = span / panel_px

        # Panel 2 & 3: ESRI satellite
        sc = Scene(x0, y0, x1, y1, epsg=epsg, m_per_px=m_px)
        clean = cv2.resize(sc.rgb, (panel_px, panel_px), interpolation=cv2.INTER_AREA)
        over = clean.copy()

        def to_p(x: float, y: float) -> tuple[int, int]:
            c, r = sc.to_px(x, y)
            return int(round(c * panel_px / sc.cols)), int(round(r * panel_px / sc.rows))

        # Draw cyan channel + 50m/100m ruler with exact origin 0 at marks center (matches rapid_lines.csv & LiDAR sparkline 1:1!)
        if row["channel_relation"] == "main_route" and row.get("dist_km") is not None:
            mc = row.get("marks_center_km")
            if mc is not None and not (isinstance(mc, float) and math.isnan(mc)):
                center_d = float(mc) * 1000.0
            else:
                bf = row.get("built_from_m")
                bf_val = 0.0 if (bf is None or (isinstance(bf, float) and math.isnan(bf))) else float(bf)
                center_d = float(row["dist_km"]) * 1000.0 - bf_val
        else:
            center_d = ref_ln.project(Point(cx, cy))
        r_lo = max(0.0, center_d - span)
        r_hi = min(ref_ln.length, center_d + span)
        ch_sub = substring(ref_ln, r_lo, r_hi)
        if isinstance(ch_sub, LineString) and ch_sub.length > 5.0:
            cpts = [to_p(x, y) for x, y in ch_sub.coords]
            for a, b in zip(cpts[:-1], cpts[1:]):
                cv2.line(over, a, b, (0, 235, 255), 2, cv2.LINE_AA)
            # Ruler ticks every 50 m from center_d
            for off in range(-400, 450, 50):
                dd = center_d + off
                if r_lo <= dd <= r_hi:
                    p = ref_ln.interpolate(dd)
                    px, py = to_p(p.x, p.y)
                    if 8 <= px < panel_px - 8 and 8 <= py < panel_px - 8:
                        cv2.circle(over, (px, py), 3 if off % 100 == 0 else 2, (0, 255, 255), -1)
                        if off % 100 == 0:
                            cv2.putText(over, f"{off:+d}", (px + 4, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1, cv2.LINE_AA)

        # Draw built rapid line (magenta, upstream ring)
        rpts = [to_p(x, y) for x, y in geom.coords]
        for a, b in zip(rpts[:-1], rpts[1:]):
            cv2.line(over, a, b, (255, 30, 220), 3, cv2.LINE_AA)
        if rpts:
            cv2.circle(over, rpts[0], 6, (255, 255, 0), 2)

        # Yellow dots = leader ends, Orange dots = hatch ticks
        for p in raw_r.get("leader_pts_utm") or []:
            px, py = to_p(p[0], p[1])
            if 0 <= px < panel_px and 0 <= py < panel_px:
                cv2.circle(over, (px, py), 5, (255, 240, 0), -1)
        for p in raw_r.get("hatch_pts_utm") or []:
            px, py = to_p(p[0], p[1])
            if 0 <= px < panel_px and 0 <= py < panel_px:
                cv2.circle(over, (px, py), 5, (255, 140, 0), -1)

        # Panel 1: Wider context from warped GeoTIFF (or white fallback)
        ctx_half = half * 2.2
        p1 = np.full((panel_px, panel_px, 3), 240, dtype=np.uint8)
        tif = cache_georef / f"sheet{sheet:02d}.tif"
        if tif.exists():
            ds = gdal.Open(str(tif))
            gt = ds.GetGeoTransform()
            tw, th = ds.RasterXSize, ds.RasterYSize
            # Compute pixel window in GeoTIFF
            gx0, gy1 = gt[0], gt[3]
            gm = gt[1]
            c0 = int(round((cx - ctx_half - gx0) / gm))
            c1 = int(round((cx + ctx_half - gx0) / gm))
            r0 = int(round((gy1 - (cy + ctx_half)) / gm))
            r1 = int(round((gy1 - (cy - ctx_half)) / gm))
            # Clamp to raster bounds
            cc0, cc1 = max(0, c0), min(tw, c1)
            rr0, rr1 = max(0, r0), min(th, r1)
            if cc1 > cc0 and rr1 > rr0:
                crop = np.stack([ds.GetRasterBand(k).ReadAsArray(cc0, rr0, cc1 - cc0, rr1 - rr0) for k in (1, 2, 3)], axis=2)
                # Paste into full context buffer
                full_c = np.full((max(1, r1 - r0), max(1, c1 - c0), 3), 240, dtype=np.uint8)
                full_c[rr0 - r0 : rr1 - r0, cc0 - c0 : cc1 - c0] = crop
                p1 = cv2.resize(full_c, (panel_px, panel_px), interpolation=cv2.INTER_AREA)
            ds = None
        # Draw black square showing Panel 2/3 zoom box inside Panel 1
        bx_lo = int(round(panel_px * (0.5 - 0.5 / 2.2)))
        bx_hi = int(round(panel_px * (0.5 + 0.5 / 2.2)))
        cv2.rectangle(p1, (bx_lo, bx_lo), (bx_hi, bx_hi), (0, 0, 0), 2)

        # LiDAR elevation sparkline below clean panel
        spark_h = 120
        spark = _render_lidar_sparkline(lidar_profs.get(rid), panel_px, spark_h)
        right_col = np.vstack([cv2.resize(clean, (panel_px, panel_px - spark_h), interpolation=cv2.INTER_AREA), spark])

        sep = np.full((panel_px, 4, 3), 40, dtype=np.uint8)
        body = np.hstack([p1, sep, over, sep, right_col])
        hdr_h = 46
        canvas = np.zeros((panel_px + hdr_h, body.shape[1], 3), dtype=np.uint8)
        canvas[hdr_h:] = body
        im = Image.fromarray(canvas)
        dr = ImageDraw.Draw(im)
        dr.text(
            (10, 5),
            f"{rid} | s{sheet:02d} | {row['grade']} ({row['grade_raw'][:36]}) | rel={row['channel_relation']} | len={row['geom_length_m']}m (lbl={row['labelled_length_m']})",
            fill=(255, 255, 130),
            font=f_hdr,
        )
        dr.text(
            (10, 25),
            f"marks {row['marks_from_m']:+.0f}..{row['marks_to_m']:+.0f}m | built {row['built_from_m']:+.0f}..{row['built_to_m']:+.0f}m | drop={row['lidar_drop_m']}m | P2_TL=({sc.x0:.0f},{sc.y1:.0f}) {span/panel_px:.2f}m/px | {row['flags']}",
            fill=(190, 235, 255),
            font=f_lbl,
        )
        fpath = out_dir / f"{rid}.jpg"
        im.save(fpath, quality=86)
        cards.append({"rapid_id": rid, "sheet": sheet, "path": str(fpath), "grade": row["grade"], "channel_relation": row["channel_relation"]})

    manifest = {"guide_slug": guide_slug, "run_tag": tag, "epsg": epsg, "cards": cards}
    (out_dir / "index.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[{guide_slug}] Rendered {len(cards)} rapid 3-panel + LiDAR cards -> {out_dir}")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--guide", required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--only", choices=["channel", "rapids", "both"], default="both")
    args = ap.parse_args()
    if args.only in ("channel", "both"):
        render_channel_strips(args.guide, run_tag=args.tag)
    if args.only in ("rapids", "both"):
        render_rapid_cards(args.guide, run_tag=args.tag)


if __name__ == "__main__":
    main()
