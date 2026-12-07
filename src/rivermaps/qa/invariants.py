"""Layer 1 Automated Hard Invariants Checker (QA_PROTOCOL.md Layer 1).

Enforces strict FAIL-loud automated gates across:
  1. Georeferencing residuals, 4-quadrant 1:50k Toporama offsets, quarantine status, & adjacent overlaps/disjoints.
  2. Annotations integrity (catches tile rotation/crop warnings recorded in `sheet_notes`).
  3. Vector CRS & topology: RFC 7946 EPSG:4326, `is_valid`, `is_simple` (ZERO self-intersections!),
     and sharp hairpin reversal kinks (`> 125 deg` between adjacent >=10 m legs).
  4. Route gaps accountability & canonical `reason` enum, PLUS hard FAIL if ANY `main_route` rapid
     crosses/bridges a `route_gap` (> 10 m outside confirmed channel segments).
  5. Rapid non-overlap, direct off-water fallback guard (`guide_marks_direct > 80 m`), and
     endpoint-aware 1 m LiDAR physical sanity (uphill drops, interior & endpoint bluff/cliff spikes,
     and impossible >150 m/km cliffs on non-chute/non-seuil rapids).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
from shapely.geometry import LineString
from shapely.ops import unary_union

from ..config import GUIDES_DIR, get_cache_dir

ROUTE_GAP_REASONS = {
    "ambiguous_island_split",
    "braided_shallow",
    "unclear_alternate_paths",
    "unmarked_estuary_delta",
    "unmarked_lake",
    "cloud_or_shadow_occluded",
    "map_page_gap",
    "canyon_unmapped",
}

CRITICAL_NOTE_RE = re.compile(
    r"(rotated\s*90|tile\s+orientation\s+note|(tile|sheet|page)\s+[^\n.]{0,30}(cropped|clipped)|misaligned\s+tile|critical\s+georef)",
    re.IGNORECASE,
)

STEEP_DROP_RE = re.compile(
    r"\b(chute|cascade|seuil|fall|falls|barrage|dam|s[0-9]|s[iv]+|k|c\d|r[456]|r[iv]+v?)\b",
    re.IGNORECASE,
)


def max_kink_angle_deg(line: LineString, min_leg_m: float = 8.0) -> tuple[float, int]:
    """Return `(max_turn_angle_deg, vertex_index)` along a projected LineString.
    180 deg = exact hairpin reversal; 0 deg = straight ahead.
    Computes angles over chords of at least `min_leg_m` so tiny 2 m discretization zigzags don't false-trigger.
    """
    coords = list(line.coords)
    if len(coords) < 3:
        return 0.0, -1
    # Decimate lightly to chords >= min_leg_m
    kept = [coords[0]]
    for pt in coords[1:-1]:
        if math.hypot(pt[0] - kept[-1][0], pt[1] - kept[-1][1]) >= min_leg_m:
            kept.append(pt)
    if math.hypot(coords[-1][0] - kept[-1][0], coords[-1][1] - kept[-1][1]) >= 2.0:
        kept.append(coords[-1])
    if len(kept) < 3:
        return 0.0, -1

    max_ang = 0.0
    max_idx = -1
    for i in range(1, len(kept) - 1):
        v1 = (kept[i][0] - kept[i - 1][0], kept[i][1] - kept[i - 1][1])
        v2 = (kept[i + 1][0] - kept[i][0], kept[i + 1][1] - kept[i][1])
        n1 = math.hypot(*v1)
        n2 = math.hypot(*v2)
        if n1 < min_leg_m * 0.5 or n2 < min_leg_m * 0.5:
            continue
        cos_a = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
        ang = math.degrees(math.acos(cos_a))
        if ang > max_ang:
            max_ang = ang
            max_idx = i
    return round(max_ang, 1), max_idx


def run_invariants(guide_slug: str) -> dict[str, Any]:
    gdir = GUIDES_DIR / guide_slug
    out_dir = gdir / "outputs"
    georef_dir = gdir / "georef"
    issues: list[dict[str, str]] = []

    def fail(code: str, msg: str) -> None:
        issues.append({"severity": "FAIL", "code": code, "message": msg})

    def warn(code: str, msg: str) -> None:
        issues.append({"severity": "WARN", "code": code, "message": msg})

    # 1. Georef invariants (including quarantine, 4-quadrant offset, & DISJOINT overlaps!)
    checks_csv = georef_dir / "checks.csv"
    if checks_csv.exists():
        with open(checks_csv, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            if r.get("ok") != "True":
                qr = r.get("quarantine_reason") or "failed"
                fail("georef_quarantined", f"Sheet {r['sheet']} failed/quarantined georeferencing ({qr})")
                continue
            rms = float(r.get("fit_rms_m") or 0.0)
            if rms > 12.0:
                fail("georef_rms_high", f"Sheet {r['sheet']} RMS {rms:.2f} m > 12 m")
            if r.get("verify_whole_offset_m"):
                woff = float(r["verify_whole_offset_m"])
                if woff > 22.0:
                    fail("georef_whole_offset_high", f"Sheet {r['sheet']} 1:50k whole offset {woff:.1f} m > 22 m")
            if r.get("verify_quad_max_offset_m"):
                qmax = float(r["verify_quad_max_offset_m"])
                if qmax > 42.0:
                    fail("georef_quad_offset_high", f"Sheet {r['sheet']} 1:50k quadrant offset {qmax:.1f} m > 42 m")
                elif qmax > 25.0:
                    warn("georef_paper_plate_distortion", f"Sheet {r['sheet']} has 1:50k corner distortion {qmax:.1f} m (25-42 m NTS paper range)")
            if r.get("internal_map_seam") == "True":
                warn("georef_internal_seam", f"Sheet {r['sheet']} has internal source-map seam (spread={r.get('verify_quad_spread_m')} m)")
            margin = float(r.get("water_margin") or 0.0)
            if margin < 0.05:
                warn("georef_margin_low", f"Sheet {r['sheet']} water-match margin {margin:.3f} < 0.05 (check visually)")

    ov_csv = georef_dir / "overlaps.csv"
    if ov_csv.exists():
        with open(ov_csv, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                st = (r.get("status") or "").upper()
                if st == "DISJOINT":
                    fail("georef_disjoint_sheets", f"Sheets {r['sheet_a']}-{r['sheet_b']} are DISJOINT (gap={r.get('gap_km')} km)")
                    continue
                if r.get("offset_m"):
                    off = float(r["offset_m"])
                    if off > 25.0:
                        fail("georef_overlap_high", f"Sheets {r['sheet_a']}-{r['sheet_b']} overlap offset {off:.1f} m > 25 m")

    # 2. Annotations integrity (catch rotated/cropped tile warnings!)
    ann_path = gdir / "annotations.json"
    ann: dict[str, Any] = {}
    epsg = 26919
    if ann_path.exists():
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
        epsg = int(ann.get("epsg", 26919))
        for note in ann.get("sheet_notes") or []:
            if CRITICAL_NOTE_RE.search(str(note)):
                fail("annotations_tile_warning", f"Critical tile crop/orientation warning in annotations.json: {str(note)[:140]}")

    # 3. Vector layer CRS & geometry validity (RFC 7946: no legacy 'crs' member in GeoJSON!)
    layers: dict[str, gpd.GeoDataFrame] = {}
    for name in ("channel", "route_gaps", "rapids", "portages", "camps", "access_points", "km_markers", "pois", "sheets"):
        p = out_dir / f"{name}.geojson"
        if not p.exists():
            fail("missing_output", f"Missing {p.name}")
            continue
        raw_gj = json.loads(p.read_text(encoding="utf-8"))
        if "crs" in raw_gj:
            fail("legacy_geojson_crs", f"{name}.geojson contains non-RFC-7946 top-level 'crs' member")
        gdf = gpd.read_file(p)
        layers[name] = gdf
        if len(gdf) > 0:
            if gdf.crs is None or gdf.crs.to_epsg() != 4326:
                fail("bad_crs", f"{name}.geojson is not EPSG:4326")
            bad_geom = int((~gdf.geometry.is_valid).sum())
            if bad_geom > 0:
                fail("invalid_geometry", f"{name}.geojson has {bad_geom} invalid geometries")

    # 4. Channel topology (`is_simple`, kink angle > 125 deg) & route_gaps accountability
    if "channel" in layers and "route_gaps" in layers:
        ch = layers["channel"]
        gaps = layers["route_gaps"]
        if len(ch) == 0:
            fail("empty_channel", "channel.geojson has 0 confirmed segments")
        else:
            ch_utm = ch.to_crs(epsg)
            for idx_row, row in ch_utm.iterrows():
                g = row.geometry
                sid = row.get("segment_id", f"S{idx_row+1:02d}")
                if isinstance(g, LineString):
                    if not g.is_simple:
                        fail("channel_self_intersection", f"Channel segment {sid} is NOT simple (contains self-intersection/loop!)")
                    kang, kidx = max_kink_angle_deg(g, min_leg_m=10.0)
                    if kang > 125.0:
                        fail("channel_hairpin_kink", f"Channel segment {sid} has {kang:.1f}° hairpin kink (>125°) at vertex ~{kidx}")
        if len(ch) > 1 and len(gaps) < len(ch) - 1:
            fail("unaccounted_channel_break", f"{len(ch)} channel segments but only {len(gaps)} documented route_gaps")
        if len(gaps) > 0 and "reason" in gaps.columns:
            for _, grow in gaps.iterrows():
                rsn = str(grow.get("reason") or "")
                if rsn not in ROUTE_GAP_REASONS:
                    fail("invalid_route_gap_reason", f"route_gap {grow.get('gap_id')} has non-canonical reason '{rsn}'")

    # 5. Rapids: non-overlap, ZERO crossing over route_gaps, no silent >80 m direct fallback, & LiDAR physical sanity!
    if "rapids" in layers:
        rap = layers["rapids"]
        if ann:
            n_ann = len(ann.get("rapids") or [])
            if len(rap) < n_ann:
                warn("rapid_count_delta", f"annotations.json has {n_ann} rapids, outputs/rapids.geojson has {len(rap)}")

        if len(rap) > 0:
            rap_utm = rap.to_crs(epsg)
            main_r = rap_utm[rap_utm["channel_relation"] == "main_route"].reset_index(drop=True)

            # 5a. Pairwise main_route overlap
            for i in range(len(main_r)):
                for j in range(i + 1, len(main_r)):
                    inter = main_r.geometry.iloc[i].intersection(main_r.geometry.iloc[j])
                    if inter.length > 8.0:
                        fail(
                            "rapid_overlap",
                            f"Main-route rapids {main_r['id'].iloc[i]} and {main_r['id'].iloc[j]} overlap by {inter.length:.1f} m",
                        )

            # 5b. ZERO main_route rapid bridging over route_gaps!
            if "channel" in layers and len(layers["channel"]) > 0 and "route_gaps" in layers and len(layers["route_gaps"]) > 0:
                ch_union = unary_union(list(layers["channel"].to_crs(epsg).geometry)).buffer(6.0)
                for _, rrow in main_r.iterrows():
                    outside = rrow.geometry.difference(ch_union)
                    if outside.length > 10.0:
                        fail(
                            "rapid_crosses_route_gap",
                            f"Main-route rapid {rrow['id']} extends {outside.length:.1f} m outside confirmed channel (bridges a route_gap!)",
                        )

            # 5c. Ban silent long direct-line fallbacks across land (`guide_marks_direct > 80 m`)
            for _, rrow in rap_utm.iterrows():
                gsrc = str(rrow.get("geom_source") or "")
                glen = float(rrow.get("geom_length_m") or rrow.geometry.length)
                qa_st = str(rrow.get("qa_status") or "")
                if gsrc == "guide_marks_direct" and glen > 80.0:
                    fail(
                        "rapid_direct_fallback_long",
                        f"Rapid {rrow['id']} fell back to direct straight line ({glen:.0f} m > 80 m) across unverified terrain",
                    )
                if "off_water_fallback" in str(rrow.get("flags") or "") and qa_st != "open":
                    fail("rapid_off_water_unflagged", f"Rapid {rrow['id']} has off_water_fallback without qa_status='open'")

            # 5d. Endpoint-aware 1 m LiDAR physical sanity checks (FAIL-loud!)
            rap_by_id = {str(r["id"]): r for _, r in rap.iterrows()}
            lp_path = get_cache_dir() / "channel" / guide_slug / "lidar_profiles.json"
            if lp_path.exists():
                lprofs = json.loads(lp_path.read_text(encoding="utf-8"))
                for rid, prof in lprofs.items():
                    rrow = rap_by_id.get(rid)
                    if rrow is None:
                        continue
                    if str(rrow.get("qa_status") or "") == "open":
                        continue
                    grade_txt = f"{rrow.get('grade', '')} {rrow.get('grade_raw', '')}"
                    is_steep = bool(STEEP_DROP_RE.search(grade_txt))
                    drop = prof.get("total_drop_m")
                    if drop is not None and float(drop) < -0.5:
                        fail("lidar_uphill_rapid", f"Rapid {rid} has negative LiDAR drop ({drop} m) — reversed or clipped onto bank")

                    elevs = [float(v) for v in (prof.get("elevations_m") or []) if v is not None]
                    if len(elevs) >= 4:
                        # Interior bluff spike (> 2.5 m above both endpoints)
                        spike = max(elevs) - max(elevs[0], elevs[-1])
                        if spike > 2.5:
                            fail("lidar_bluff_spike", f"Rapid {rid} climbs +{spike:.2f} m above endpoints — channel detoured onto bluff/bank")

                        # Monotonic bank-climb check: water NEVER flows uphill > 2.5 m anywhere along a rapid
                        # (catches multi-sample bank climbs like Aigle R04-023 +4.09 m cliff U-turn!)
                        run_min = elevs[0]
                        max_rise_after_min = 0.0
                        for ev in elevs[1:]:
                            if ev < run_min:
                                run_min = ev
                            else:
                                max_rise_after_min = max(max_rise_after_min, ev - run_min)
                        if max_rise_after_min > 2.5:
                            fail("lidar_bank_climb", f"Rapid {rid} climbs +{max_rise_after_min:.2f} m uphill after reaching lower water (bank/cliff excursion)")

                        # Endpoint cliff/bank spike: start or end jumps > 2.5 m above local interior floor on a non-steep rapid!
                        if not is_steep and len(elevs) >= 6:
                            start_jump = elevs[0] - min(elevs[1:4])
                            end_jump = elevs[-1] - min(elevs[-4:-1])
                            if start_jump > 2.5:
                                fail("lidar_endpoint_cliff", f"Rapid {rid} starts +{start_jump:.2f} m above immediate downstream water (bank/bluff start)")
                            if end_jump > 2.5:
                                fail("lidar_endpoint_cliff", f"Rapid {rid} ends +{end_jump:.2f} m above immediate upstream water (bank/bluff finish)")

                    max_sl = prof.get("max_local_slope_m_km")
                    if not is_steep and max_sl is not None and float(max_sl) > 180.0:
                        fail("lidar_non_chute_cliff", f"Non-chute rapid {rid} ({rrow.get('grade')}) has extreme slope {max_sl:.1f} m/km > 180 m/km")

    n_fail = sum(1 for i in issues if i["severity"] == "FAIL")
    n_warn = sum(1 for i in issues if i["severity"] == "WARN")
    report = {
        "guide_slug": guide_slug,
        "passed": n_fail == 0,
        "fails": n_fail,
        "warnings": n_warn,
        "issues": issues,
        "counts": {k: len(v) for k, v in layers.items()},
    }
    print(f"[{guide_slug}] Layer 1 Invariants: {'PASS' if report['passed'] else 'FAIL'} (fails={n_fail}, warns={n_warn}) counts={report['counts']}")
    for it in issues:
        print(f"  [{it['severity']}] {it['code']}: {it['message']}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--guide", required=True)
    args = ap.parse_args()
    run_invariants(args.guide)


if __name__ == "__main__":
    main()
