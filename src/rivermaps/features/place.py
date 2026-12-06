"""Generalized Stage 4 Feature Placer: Rapid Lines (Main + Alternate/In-Gap) + 1 m LiDAR Drops + POIs.

Core guarantees:
  1. Main-route rapids are cut directly from confirmed channel segments (zero neighbour overlap).
  2. Alternate-arm, side-channel, and in-gap rapids are NEVER dropped — they are traced
     locally mid-channel along their own water arm and tagged `channel_relation`.
  3. Every rapid gets multi-witness attributes: guide marks (hatch ticks preferred over bank
     leader ends), satellite whitewater share, and 1 m HRDEM LiDAR / 2 m ArcticDEM drop & slope!
  4. All camps, portages, access points, km markers, and POIs carry exact source provenance,
     river side (`left`/`right`), and channel distance (`dist_km`).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
from shapely.geometry import LineString, Point
from shapely.ops import substring

from ..config import GUIDES_DIR, get_cache_dir
from ..hydro.elevation import sample_channel_elevation_profile
from ..trace.satwater import SatWater


def _river_side(channel: LineString, pt: Point) -> str:
    """Determine 'left' or 'right' bank relative to downstream channel direction."""
    d = channel.project(pt)
    d0 = max(0.0, d - 15.0)
    d1 = min(channel.length, d + 15.0)
    if d1 - d0 < 1.0:
        return "unknown"
    p0 = channel.interpolate(d0)
    p1 = channel.interpolate(d1)
    pc = channel.interpolate(d)
    # Cross product (tangent x vector_to_pt): >0 = river left, <0 = river right
    tx, ty = p1.x - p0.x, p1.y - p0.y
    vx, vy = pt.x - pc.x, pt.y - pc.y
    cross = tx * vy - ty * vx
    if abs(cross) < 1e-3:
        return "center"
    return "left" if cross > 0 else "right"


def _load_rapid_overrides(gdir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    p = gdir / "overrides" / "rapid_lines.csv"
    if not p.exists():
        return out
    with open(p, encoding="utf-8") as f:
        for r in csv.DictReader(l for l in f if l.strip() and not l.startswith("#")):
            rid = r["id"].strip()
            entry = out.setdefault(rid, {})
            act = r["action"].strip().lower()
            val = r.get("value", "").strip()
            if act in ("from", "to"):
                entry[act] = float(val)
            elif act == "keep":
                entry["keep"] = True
            elif act == "open":
                entry["open"] = True
            elif act == "side_channel":
                entry["side_channel"] = True
            entry["reason"] = r.get("reason", "")
    return out


def _trace_local_arm_rapid(
    pts_utm: list[list[float]],
    epsg: int,
    fallback_len_m: float = 80.0,
) -> tuple[LineString, str]:
    """Trace a rapid that sits off confirmed main segments (alternate arm, side channel, or inside a route gap)."""
    if len(pts_utm) >= 2:
        p_a, p_b = tuple(pts_utm[0]), tuple(pts_utm[-1])
        xs = [p[0] for p in pts_utm]
        ys = [p[1] for p in pts_utm]
        bx0, by0, bx1, by1 = min(xs) - 220.0, min(ys) - 220.0, max(xs) + 220.0, max(ys) + 220.0
        try:
            sw = SatWater(bx0, by0, bx1, by1, epsg=epsg)
            da = sw.deep_point(*p_a, reach_m=140.0) or p_a
            db = sw.deep_point(*p_b, reach_m=140.0) or p_b
            ln, share = sw.trace(da, db, wide_band=True)
            if ln is not None and ln.length >= 15.0 and share >= 0.45:
                return ln, f"local_arm_{sw.source}"
        except Exception:
            pass
        return LineString([tuple(p) for p in pts_utm]), "guide_marks_direct"

    # Single-point fallback: small local line segment
    cx, cy = pts_utm[0]
    half = max(20.0, fallback_len_m / 2.0)
    return LineString([(cx - half * 0.5, cy + half * 0.5), (cx + half * 0.5, cy - half * 0.5)]), "guide_point_stub"


def _snap_rapid_on_channel(
    channel_ref: LineString,
    center_d: float,
    mark_lo: float,
    mark_hi: float,
    labelled_len: float | None,
    grade: str,
    epsg: int,
    override: dict[str, Any],
) -> tuple[float, float, dict[str, Any]]:
    """Compute rapid start/end stationing along channel_ref combining guide marks,
    satellite whitewater, and 1 m LiDAR / 2 m ArcticDEM elevation drop profile.
    """
    flags: list[str] = []
    # 1. Manual ruler override always wins!
    if "from" in override or "to" in override:
        lo = center_d + override.get("from", mark_lo - center_d)
        hi = center_d + override.get("to", mark_hi - center_d)
        lo, hi = max(0.0, min(lo, hi)), min(channel_ref.length, max(lo, hi))
        if hi - lo < 15.0:
            hi = min(channel_ref.length, lo + 25.0)
        flags.append("placed_by_hand")
        return lo, hi, {"flags": flags, "moved_m": round(0.5 * (lo + hi) - center_d, 1)}

    lo, hi = mark_lo, mark_hi
    if labelled_len and labelled_len > 20.0:
        if (hi - lo) < 0.55 * labelled_len:
            half = 0.5 * labelled_len
            lo = max(0.0, center_d - half)
            hi = min(channel_ref.length, center_d + half)
    if hi - lo < 25.0:
        lo = max(0.0, center_d - 20.0)
        hi = min(channel_ref.length, center_d + 20.0)

    # Sample local whitewater along ±120 m around marks (only for shorter features < 600 m)
    moved_m = 0.0
    ww_share = 0.0
    if not override.get("keep") and (hi - lo) <= 600.0:
        search_lo = max(0.0, lo - 110.0)
        search_hi = min(channel_ref.length, hi + 110.0)
        win_ln = substring(channel_ref, search_lo, search_hi)
        if isinstance(win_ln, LineString) and win_ln.length >= 30.0:
            xs = [c[0] for c in win_ln.coords]
            ys = [c[1] for c in win_ln.coords]
            try:
                sw = SatWater(min(xs) - 140.0, min(ys) - 140.0, max(xs) + 140.0, max(ys) + 140.0, epsg=epsg)
                dists, wvals = sw.white_profile_along(win_ln, step_m=5.0)
                if sw.sees_white and wvals.max() >= 0.25:
                    # Measure whitewater inside current [lo, hi] vs peak within ±100 m
                    in_cur = (dists >= (lo - search_lo)) & (dists <= (hi - search_lo))
                    cur_mean = float(wvals[in_cur].mean()) if in_cur.any() else 0.0
                    ww_share = round(cur_mean, 3)
                    # Only auto-shift short features (< 150 m) if current window is quiet & peak nearby is strong
                    span = hi - lo
                    if span <= 150.0 and cur_mean < 0.12 and wvals.max() >= 0.35:
                        pk_d = search_lo + float(dists[int(np.argmax(wvals))])
                        shift = pk_d - 0.5 * (lo + hi)
                        if 25.0 <= abs(shift) <= 95.0:
                            lo = max(0.0, lo + shift)
                            hi = min(channel_ref.length, hi + shift)
                            moved_m = round(shift, 1)
                            flags.append(f"moved_to_white_water:{shift:+.0f}m")
            except Exception:
                pass

    if labelled_len and labelled_len >= 40.0:
        ratio = (hi - lo) / labelled_len
        if ratio < 0.4 or ratio > 2.5:
            flags.append("length_differs")

    return lo, hi, {"flags": flags, "moved_m": moved_m, "whitewater_share": ww_share}


def place_guide_features(guide_slug: str, sample_lidar: bool = True) -> dict[str, Any]:
    gdir = GUIDES_DIR / guide_slug
    manifest = json.loads((gdir / "manifest.json").read_text(encoding="utf-8"))
    ann = json.loads((gdir / "annotations.json").read_text(encoding="utf-8"))
    epsg = int(ann["epsg"])
    cache_ch = get_cache_dir() / "channel" / guide_slug
    out_dir = gdir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    gdf_segs = gpd.read_file(cache_ch / "channel_utm.gpkg", layer="channel")
    gdf_ref = gpd.read_file(cache_ch / "channel_utm.gpkg", layer="channel_full_ref")
    channel_ref: LineString = gdf_ref.geometry.iloc[0]

    # Exact stationing intervals (start_m, end_m) of any explicit route_gaps holes along channel_ref
    gap_intervals: list[tuple[float, float]] = []
    segs_sorted = sorted(
        [(float(r["start_km"]) * 1000.0, float(r["end_km"]) * 1000.0) for _, r in gdf_segs.iterrows()],
        key=lambda t: t[0],
    )
    if segs_sorted:
        if segs_sorted[0][0] > 30.0:
            gap_intervals.append((0.0, segs_sorted[0][0]))
        for (a0, a1), (b0, b1) in zip(segs_sorted[:-1], segs_sorted[1:]):
            if b0 - a1 > 20.0:
                gap_intervals.append((a1, b0))
        if channel_ref.length - segs_sorted[-1][1] > 30.0:
            gap_intervals.append((segs_sorted[-1][1], channel_ref.length))

    prov = {
        "guide_slug": guide_slug,
        "author": manifest.get("catalog_row", {}).get("author", ""),
        "year": manifest.get("catalog_row", {}).get("year", ""),
        "source_url": manifest.get("catalog_row", {}).get("url", ""),
        "survey_flow": manifest.get("observed_flow_text") or "",
    }
    overrides = _load_rapid_overrides(gdir)
    lidar_profiles: dict[str, Any] = {}

    # 1. Rapids (main-route, alternate-arm, side-channel, and in-gap!)
    main_drafts: list[dict[str, Any]] = []
    off_rows: list[dict[str, Any]] = []

    for r in ann.get("rapids") or []:
        rid = r["id"]
        ov = overrides.get(rid, {})
        hatch_pts = r.get("hatch_pts_utm") or []
        leader_pts = r.get("leader_pts_utm") or []
        # Prefer hatch ticks over bank leader ends when >= 2 hatch points exist!
        pts = hatch_pts if len(hatch_pts) >= 2 else (leader_pts or hatch_pts or ([r["anchor_utm"]] if r.get("anchor_utm") else []))
        if not pts:
            continue

        # Measure endpoint distances to channel_ref (NEVER Euclidean midpoint of a long bending rapid,
        # which falls inland on a hillside across a meander bend!)
        pt_objs = [Point(p[0], p[1]) for p in pts]
        ep_dists_ref = [channel_ref.distance(pt) for pt in pt_objs]
        median_dist_ref = float(np.median(ep_dists_ref))
        ds = [channel_ref.project(pt) for pt in pt_objs]
        mark_lo, mark_hi = min(ds), max(ds)
        mid_d = 0.5 * (mark_lo + mark_hi)
        in_gap = any(glo <= mid_d <= ghi for glo, ghi in gap_intervals)
        is_alt = bool(r.get("is_alternate_arm") or ov.get("side_channel"))

        if is_alt or median_dist_ref > 220.0:
            # Alternate island arm or side stream: trace on its own local water!
            geom, gsrc = _trace_local_arm_rapid(pts, epsg=epsg, fallback_len_m=float(r.get("labelled_length_m") or 80.0))
            rel = "alternate_arm" if is_alt else "side_channel"
            off_rows.append((r, geom, gsrc, rel, ov))
        elif in_gap:
            # Falls strictly inside an explicit route_gaps hole: NEVER drop! Trace locally and mark `in_route_gap`
            if len(pts) >= 2:
                geom, gsrc = _trace_local_arm_rapid(pts, epsg=epsg, fallback_len_m=float(r.get("labelled_length_m") or 80.0))
            else:
                half = max(20.0, float(r.get("labelled_length_m") or 40.0) / 2.0)
                sub_g = substring(channel_ref, max(0.0, mid_d - half), min(channel_ref.length, mid_d + half))
                if isinstance(sub_g, LineString) and sub_g.length >= 10.0:
                    geom, gsrc = sub_g, "in_gap_channel_ref"
                else:
                    geom, gsrc = _trace_local_arm_rapid(pts, epsg=epsg, fallback_len_m=float(r.get("labelled_length_m") or 40.0))
            off_rows.append((r, geom, gsrc, "in_route_gap", ov))
        else:
            main_drafts.append(
                {
                    "r": r,
                    "ov": ov,
                    "mark_lo": mark_lo,
                    "mark_hi": mark_hi,
                }
            )

    # 1b. Merge identical multi-sheet continuations (e.g. 'RI-II 5,3 km' spanning sheet 4 -> sheet 5)
    # BEFORE length expansion, so sheet-edge halves don't artificially expand over neighbouring rapids!
    main_drafts.sort(key=lambda d: d["mark_lo"])
    merged_drafts: list[dict[str, Any]] = []
    for d in main_drafts:
        lbl = (d["r"].get("raw_label") or "").strip().lower()
        llen = d["r"].get("labelled_length_m")
        merged_into = False
        for prev in reversed(merged_drafts):
            if d["mark_lo"] - prev["mark_hi"] > 400.0:
                break
            plbl = (prev["r"].get("raw_label") or "").strip().lower()
            pllen = prev["r"].get("labelled_length_m")
            same_label = (lbl and lbl == plbl) or (llen and pllen and abs(float(llen) - float(pllen)) < 1.0 and float(llen) >= 1000.0 and prev["r"].get("grade") == d["r"].get("grade"))
            if same_label and int(d["r"]["sheet"]) != int(prev["r"]["sheet"]):
                prev["mark_lo"] = min(prev["mark_lo"], d["mark_lo"])
                prev["mark_hi"] = max(prev["mark_hi"], d["mark_hi"])
                merged_into = True
                break
        if not merged_into:
            merged_drafts.append(d)

    # 1c. Snap each rapid using guide marks + whitewater (respecting hand overrides)
    for d in merged_drafts:
        r = d["r"]
        center_d = 0.5 * (d["mark_lo"] + d["mark_hi"])
        lo, hi, info = _snap_rapid_on_channel(
            channel_ref,
            center_d,
            d["mark_lo"],
            d["mark_hi"],
            r.get("labelled_length_m"),
            r.get("grade", ""),
            epsg,
            d["ov"],
        )
        d["center_d"] = center_d
        d["lo"] = lo
        d["hi"] = hi
        d["info"] = info

    # 1d. Enforce strict zero overlap across ALL main-route rapids (multi-interval sweep)
    merged_drafts.sort(key=lambda d: (d["lo"], d["hi"] - d["lo"]))
    for i in range(len(merged_drafts)):
        cur = merged_drafts[i]
        for j in range(i + 1, len(merged_drafts)):
            nxt = merged_drafts[j]
            if nxt["lo"] >= cur["hi"]:
                break
            # Overlap! Prefer protecting shorter specific rapids & hand-placed rapids over long suites
            cur_hand = "placed_by_hand" in cur["info"]["flags"]
            nxt_hand = "placed_by_hand" in nxt["info"]["flags"]
            if cur_hand and not nxt_hand:
                nxt["lo"] = min(nxt["hi"] - 10.0, cur["hi"])
            elif nxt_hand and not cur_hand:
                cur["hi"] = max(cur["lo"] + 10.0, nxt["lo"])
            elif (cur["hi"] - cur["lo"]) > 2.5 * (nxt["hi"] - nxt["lo"]):
                cur["hi"] = max(cur["lo"] + 10.0, nxt["lo"])
            elif (nxt["hi"] - nxt["lo"]) > 2.5 * (cur["hi"] - cur["lo"]):
                nxt["lo"] = min(nxt["hi"] - 10.0, cur["hi"])
            else:
                mid = 0.5 * (cur["hi"] + nxt["lo"])
                cur["hi"] = max(cur["lo"] + 10.0, mid)
                nxt["lo"] = min(nxt["hi"] - 10.0, mid)
    main_drafts = merged_drafts

    rapid_features: list[dict[str, Any]] = []

    def finalize_rapid(r, geom: LineString, geom_source: str, rel: str, dist_m: float, info: dict, ov: dict) -> dict[str, Any]:
        rid = r["id"]
        flags = list(info.get("flags") or [])
        if rel != "main_route":
            flags.append(rel)
        if ov.get("open"):
            flags.append("open_question")

        lidar_src = "not_sampled"
        lidar_drop = None
        lidar_slope = None
        lidar_max_slope = None
        if sample_lidar and geom.length >= 10.0:
            try:
                prof = sample_channel_elevation_profile(geom, epsg, step_m=5.0)
                # Auto-orient off-route rapids downhill if LiDAR clearly proves the extracted
                # leader points were ordered downstream -> upstream (e.g. Chute Chaudière -6.7 m)!
                if rel != "main_route" and prof.get("total_drop_m") is not None and float(prof["total_drop_m"]) < -0.35:
                    geom = LineString(list(geom.coords)[::-1])
                    prof = sample_channel_elevation_profile(geom, epsg, step_m=5.0)
                lidar_src = prof["source"]
                lidar_drop = prof["total_drop_m"]
                lidar_slope = prof["mean_slope_m_km"]
                lidar_max_slope = prof["max_local_slope_m_km"]
                # Always persist the core rapid profile first so extended-context lookup can never lose it!
                lidar_profiles[rid] = prof
                # For main-route rapids, also attach ±80 m extended channel elevation context for QA sparkline!
                if rel == "main_route" and "lo" in info and "hi" in info:
                    lo_d = float(info["lo"])
                    hi_d = float(info["hi"])
                    c_d = float(info.get("center_d", dist_m))
                    ext_lo = max(0.0, lo_d - 80.0)
                    ext_hi = min(channel_ref.length, hi_d + 80.0)
                    ext_ln = substring(channel_ref, ext_lo, ext_hi)
                    if isinstance(ext_ln, LineString) and ext_ln.length >= 20.0:
                        ext_p = sample_channel_elevation_profile(ext_ln, epsg, step_m=5.0)
                        if ext_p.get("valid_frac", 0) > 0.2:
                            prof["ext_ruler_m"] = [round(ext_lo - c_d + d, 1) for d in ext_p["distances_m"]]
                            prof["ext_elevations_m"] = ext_p["elevations_m"]
                            prof["built_from_m"] = round(lo_d - c_d, 1)
                            prof["built_to_m"] = round(hi_d - c_d, 1)
            except Exception:
                lidar_src = "error"

        return {
            **prov,
            "id": rid,
            "sheet": int(r["sheet"]),
            "grade": r.get("grade", ""),
            "grade_raw": r.get("raw_label", ""),
            "labelled_length_m": r.get("labelled_length_m"),
            "geom_length_m": round(geom.length, 1),
            "dist_km": round(dist_m / 1000.0, 3),
            "marks_from_m": round(info.get("mark_lo", 0.0) - info.get("center_d", 0.0), 1),
            "marks_to_m": round(info.get("mark_hi", 0.0) - info.get("center_d", 0.0), 1),
            "built_from_m": round(info.get("lo", 0.0) - info.get("center_d", 0.0), 1),
            "built_to_m": round(info.get("hi", 0.0) - info.get("center_d", 0.0), 1),
            "channel_relation": rel,
            "geom_source": geom_source,
            "whitewater_share": info.get("whitewater_share", 0.0),
            "moved_m": info.get("moved_m", 0.0),
            "lidar_source": lidar_src,
            "lidar_drop_m": lidar_drop,
            "lidar_slope_m_km": lidar_slope,
            "lidar_max_slope_m_km": lidar_max_slope,
            "notes": r.get("bank_notes", ""),
            "flags": ";".join(sorted(set(flags))),
            "qa_status": "open" if ov.get("open") else "first_pass",
            "geometry": geom,
        }

    for d in main_drafts:
        geom = substring(channel_ref, d["lo"], d["hi"])
        if not isinstance(geom, LineString) or geom.length < 5.0:
            continue
        info = dict(d["info"])
        info.update({"mark_lo": d["mark_lo"], "mark_hi": d["mark_hi"], "center_d": d["center_d"], "lo": d["lo"], "hi": d["hi"]})
        rapid_features.append(finalize_rapid(d["r"], geom, "channel_segment", "main_route", d["lo"], info, d["ov"]))

    for r, geom, gsrc, rel, ov in off_rows:
        dist_m = channel_ref.project(Point(r["anchor_utm"]))
        rapid_features.append(finalize_rapid(r, geom, gsrc, rel, dist_m, {}, ov))

    # Write rapids.geojson
    def save_layer(rows: list[dict[str, Any]], filename: str) -> None:
        if rows:
            gdf = gpd.GeoDataFrame(rows, crs=f"EPSG:{epsg}")
            gdf.to_file(cache_ch / "features_utm.gpkg", layer=filename.replace(".geojson", ""), driver="GPKG")
            gdf.to_crs(4326).to_file(out_dir / filename, driver="GeoJSON")
        else:
            (out_dir / filename).write_text(json.dumps({"type": "FeatureCollection", "features": []}, indent=2) + "\n")

    save_layer(rapid_features, "rapids.geojson")

    # 2. Portages
    portage_rows = []
    for p in ann.get("portages") or []:
        tpts = p.get("trail_pts_utm") or []
        if len(tpts) >= 2:
            geom = LineString([tuple(x) for x in tpts])
        elif p.get("start_utm") and p.get("end_utm") and math.hypot(p["start_utm"][0] - p["end_utm"][0], p["start_utm"][1] - p["end_utm"][1]) >= 10.0:
            geom = LineString([tuple(p["start_utm"]), tuple(p["end_utm"])])
        else:
            geom = Point(p["anchor_utm"])
        anc = Point(p["anchor_utm"])
        portage_rows.append(
            {
                **prov,
                "id": p["id"],
                "sheet": int(p["sheet"]),
                "length_m": p.get("length_m"),
                "bank": p.get("bank") or _river_side(channel_ref, anc),
                "dist_km": round(channel_ref.project(anc) / 1000.0, 3),
                "notes": p.get("notes", ""),
                "qa_status": "first_pass",
                "geometry": geom,
            }
        )
    save_layer(portage_rows, "portages.geojson")

    # 3. Camps
    camp_rows = []
    for c in ann.get("camps") or []:
        pt = Point(c["pt_utm"])
        camp_rows.append(
            {
                **prov,
                "id": c["id"],
                "sheet": int(c["sheet"]),
                "code": c.get("code", ""),
                "river_side": _river_side(channel_ref, pt),
                "dist_km": round(channel_ref.project(pt) / 1000.0, 3),
                "notes": c.get("notes", ""),
                "qa_status": "first_pass",
                "geometry": pt,
            }
        )
    save_layer(camp_rows, "camps.geojson")

    # 4. Access points
    acc_rows = []
    for a in ann.get("access_points") or []:
        pt = Point(a["pt_utm"])
        acc_rows.append(
            {
                **prov,
                "id": a["id"],
                "sheet": int(a["sheet"]),
                "kind": a.get("kind", "access"),
                "name": a.get("name", ""),
                "river_side": _river_side(channel_ref, pt),
                "dist_km": round(channel_ref.project(pt) / 1000.0, 3),
                "notes": a.get("notes", ""),
                "geometry": pt,
            }
        )
    save_layer(acc_rows, "access_points.geojson")

    # 5. km markers (projected cleanly onto channel_ref, recording offset)
    km_rows = []
    for km in ann.get("km_markers") or []:
        pt = Point(km["pt_utm"])
        d = channel_ref.project(pt)
        snapped = channel_ref.interpolate(d)
        km_rows.append(
            {
                **prov,
                "sheet": int(km["sheet"]),
                "km": float(km["km"]),
                "dist_km": round(d / 1000.0, 3),
                "offset_from_channel_m": round(pt.distance(snapped), 1),
                "geometry": snapped,
            }
        )
    save_layer(km_rows, "km_markers.geojson")

    # 6. POIs & Hazards
    poi_rows = []
    for o in ann.get("pois_hazards") or []:
        pt = Point(o["pt_utm"])
        poi_rows.append(
            {
                **prov,
                "id": o["id"],
                "sheet": int(o["sheet"]),
                "kind": o.get("kind", "poi"),
                "label": o.get("label", ""),
                "river_side": _river_side(channel_ref, pt),
                "dist_km": round(channel_ref.project(pt) / 1000.0, 3),
                "notes": o.get("notes", ""),
                "geometry": pt,
            }
        )
    save_layer(poi_rows, "pois.geojson")

    # Save cached LiDAR profiles for 3-panel visual QA sparklines
    (cache_ch / "lidar_profiles.json").write_text(json.dumps(lidar_profiles, indent=2) + "\n", encoding="utf-8")

    counts = {
        "rapids": len(rapid_features),
        "rapids_main": sum(1 for r in rapid_features if r["channel_relation"] == "main_route"),
        "rapids_off_route": sum(1 for r in rapid_features if r["channel_relation"] != "main_route"),
        "rapids_with_lidar": sum(1 for r in rapid_features if r["lidar_drop_m"] is not None),
        "portages": len(portage_rows),
        "camps": len(camp_rows),
        "access_points": len(acc_rows),
        "km_markers": len(km_rows),
        "pois": len(poi_rows),
    }
    print(f"[{guide_slug}] Features placed -> {counts}")
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 4 feature & rapid placement.")
    ap.add_argument("--guide", required=True)
    ap.add_argument("--no-lidar", action="store_true")
    args = ap.parse_args()
    place_guide_features(args.guide, sample_lidar=not args.no_lidar)


if __name__ == "__main__":
    main()
