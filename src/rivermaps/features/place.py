"""Generalized Stage 4 Feature Placer: Rapid Lines (Main + Alternate/Tributary/In-Gap) + 1 m LiDAR Drops + POIs.

Core guarantees:
  1. Main-route rapids are cut ONLY from confirmed channel segments (ZERO overlap across neighbours
     AND ZERO bridging over `route_gaps` — suites spanning a gap or a nested short rapid split cleanly!).
  2. Alternate-arm, side-channel, tributary, and in-gap rapids are NEVER dropped — they are traced
     locally mid-channel WITH 1 m HRDEM LiDAR HAND guidance (never climbing hillside ridges!), and
     any failed fallback > 80 m is explicitly flagged `off_water_fallback;open_question`.
  3. Short steep features (`Chute`/`K`/`Seuil`) combine guide marks + satellite whitewater +
     1 m LiDAR max-slope cliff snapping, strictly bounded by neighbouring rapids (no leapfrogging!).
  4. Canonical unified RFC 7946 schema across all rivers (including `name`, `marks_center_km`,
     normalized English `river_side`/`bank`, and exact provenance).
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
from shapely.geometry import LineString, Point
from shapely.ops import substring

from ..config import GUIDES_DIR, get_cache_dir, write_rfc7946_geojson
from ..hydro.elevation import sample_channel_elevation_profile
from ..trace.channel import _apply_lidar_hand, _unloop_coords
from ..trace.satwater import SatWater


def normalize_side(raw: str | None) -> str:
    """Normalize French/English bank/river_side labels to canonical English enum."""
    if not raw:
        return ""
    s = raw.strip().lower()
    if s in ("left", "l", "g", "rg", "gauche", "rive gauche", "left bank"):
        return "left"
    if s in ("right", "r", "d", "rd", "droite", "rive droite", "right bank"):
        return "right"
    if s in ("center", "centre", "c", "mid", "middle"):
        return "center"
    if s in ("both", "les deux", "g/d", "d/g", "l/r", "r/l"):
        return "both"
    if s in ("unknown", "inconnu", "?"):
        return "unknown"
    if "gauche" in s:
        return "left"
    if "droite" in s:
        return "right"
    return "unknown"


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
    tx, ty = p1.x - p0.x, p1.y - p0.y
    vx, vy = pt.x - pc.x, pt.y - pc.y
    cross = tx * vy - ty * vx
    if abs(cross) < 1e-3:
        return "center"
    return "left" if cross > 0 else "right"


def _parse_coords_value(val: str) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for tok in val.split(";"):
        tok = tok.strip()
        if not tok:
            continue
        parts = [p.strip() for p in tok.split(",")]
        if len(parts) == 2:
            pts.append((float(parts[0]), float(parts[1])))
    return pts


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
            elif act == "relation":
                entry["relation"] = val.lower()
            elif act == "coords":
                pts = _parse_coords_value(val)
                if len(pts) >= 2:
                    entry["coords"] = pts
            elif act == "arm_trace":
                pts = _parse_coords_value(val)
                if len(pts) >= 2:
                    entry["arm_trace"] = pts
            entry["reason"] = r.get("reason", "")
    return out


def _trace_local_arm_rapid(
    pts_utm: list[list[float]] | list[tuple[float, float]],
    epsg: int,
    fallback_len_m: float = 80.0,
) -> tuple[LineString, str, list[str]]:
    """Trace a rapid off confirmed main segments (alternate arm, side channel, tributary, or
    inside a route gap) WITH 1 m HRDEM LiDAR / 2 m ArcticDEM HAND guidance so it never climbs
    hillside shadows or dry gravel ridges!
    """
    extra_flags: list[str] = []
    if len(pts_utm) >= 2:
        p_a, p_b = (float(pts_utm[0][0]), float(pts_utm[0][1])), (float(pts_utm[-1][0]), float(pts_utm[-1][1]))
        xs = [float(p[0]) for p in pts_utm]
        ys = [float(p[1]) for p in pts_utm]
        bx0, by0, bx1, by1 = min(xs) - 240.0, min(ys) - 240.0, max(xs) + 240.0, max(ys) + 240.0
        guide_ln = LineString([(float(p[0]), float(p[1])) for p in pts_utm])
        for force_map in (False, True):
            try:
                sw = SatWater(bx0, by0, bx1, by1, epsg=epsg, force_map=force_map)
                _apply_lidar_hand(sw, guide_ln)
                da = sw.deep_point(*p_a, reach_m=70.0) or sw.snap_via_point(*p_a, max_snap_m=35.0) or p_a
                db = sw.deep_point(*p_b, reach_m=70.0) or sw.snap_via_point(*p_b, max_snap_m=35.0) or p_b
                if math.hypot(da[0] - db[0], da[1] - db[1]) < 10.0:
                    continue
                ln, share = sw.trace(da, db, wide_band=True)
                if ln is not None and ln.length >= 15.0 and share >= 0.45:
                    clean_ln = LineString(_unloop_coords(list(ln.coords)))
                    src_tag = f"local_arm_{'map' if force_map else sw.source}"
                    return clean_ln, src_tag, extra_flags
            except Exception:
                continue

        # Fallback: direct marks polyline — NEVER silently trust long/off-water straight jumps!
        if guide_ln.length > 80.0:
            extra_flags.extend(["off_water_fallback", "open_question"])
        return guide_ln, "guide_marks_direct", extra_flags

    cx, cy = float(pts_utm[0][0]), float(pts_utm[0][1])
    half = max(20.0, fallback_len_m / 2.0)
    extra_flags.append("guide_point_stub")
    return LineString([(cx - half * 0.5, cy + half * 0.5), (cx + half * 0.5, cy - half * 0.5)]), "guide_point_stub", extra_flags


def _is_steep_drop_grade(grade: str, raw_label: str) -> bool:
    s = f"{grade} {raw_label}".lower()
    return bool(re.search(r"\b(chute|cascade|seuil|fall|falls|s[0-9]|s[iv]+|k|c\d|r[456]|r[iv]+v?)\b", s)) or grade.upper() in ("C", "K", "CHUTE", "SEUIL", "SII", "SIII", "SIV", "SV", "SVI", "RIV", "RV", "RVI", "R4", "R5", "R6")


def _snap_rapid_on_channel(
    channel_ref: LineString,
    center_d: float,
    mark_lo: float,
    mark_hi: float,
    labelled_len: float | None,
    grade: str,
    raw_label: str,
    epsg: int,
    override: dict[str, Any],
    min_bound_d: float = 0.0,
    max_bound_d: float | None = None,
    sample_lidar: bool = True,
) -> tuple[float, float, dict[str, Any]]:
    """Compute rapid start/end stationing along channel_ref combining guide marks,
    satellite whitewater, and 1 m LiDAR max-slope cliff snapping — strictly bounded
    between `[min_bound_d, max_bound_d]` so auto-snaps NEVER leapfrog adjacent rapids!
    """
    flags: list[str] = []
    max_d = channel_ref.length if max_bound_d is None else min(channel_ref.length, max_bound_d)
    min_d = max(0.0, min_bound_d)

    # 1. Manual ruler override always wins!
    if "from" in override or "to" in override:
        lo = center_d + override.get("from", mark_lo - center_d)
        hi = center_d + override.get("to", mark_hi - center_d)
        lo, hi = max(0.0, min(lo, hi)), min(channel_ref.length, max(lo, hi))
        if hi - lo < 15.0:
            hi = min(channel_ref.length, lo + 25.0)
        flags.append("placed_by_hand")
        return lo, hi, {"flags": flags, "moved_m": round(0.5 * (lo + hi) - center_d, 1), "whitewater_share": 0.0}

    lo, hi = mark_lo, mark_hi
    if labelled_len and labelled_len > 20.0:
        if (hi - lo) < 0.55 * labelled_len:
            half = 0.5 * labelled_len
            lo = max(0.0, center_d - half)
            hi = min(channel_ref.length, center_d + half)
    if hi - lo < 25.0:
        lo = max(0.0, center_d - 20.0)
        hi = min(channel_ref.length, center_d + 20.0)

    moved_m = 0.0
    ww_share = 0.0
    span = hi - lo

    # 2a. For steep discrete drops (`Chute`/`Seuil`/`K` <= 150 m), snap onto 1 m LiDAR max-slope cliff!
    snapped_lidar = False
    if sample_lidar and not override.get("keep") and span <= 150.0 and _is_steep_drop_grade(grade, raw_label):
        s_lo = max(min_d, lo - 95.0)
        s_hi = min(max_d, hi + 95.0)
        if s_hi - s_lo >= 40.0:
            win_ln = substring(channel_ref, s_lo, s_hi)
            if isinstance(win_ln, LineString) and win_ln.length >= 35.0:
                try:
                    prof = sample_channel_elevation_profile(win_ln, epsg, step_m=5.0)
                    if prof.get("source") in ("hrdem_lidar_1m", "arcticdem_2m") and prof.get("valid_frac", 0) >= 0.7:
                        dists = np.array(prof["distances_m"], dtype=float)
                        elevs = np.array([np.nan if v is None else float(v) for v in prof["elevations_m"]], dtype=float)
                        valid = ~np.isnan(elevs)
                        if valid.sum() >= 6:
                            ei = np.interp(dists, dists[valid], elevs[valid])
                            # 20 m rolling drop (positive downstream)
                            w_step = max(1, int(round(20.0 / 5.0)))
                            if len(ei) > w_step:
                                slopes = (ei[:-w_step] - ei[w_step:]) / np.maximum(1.0, dists[w_step:] - dists[:-w_step]) * 1000.0
                                pk_i = int(np.argmax(slopes))
                                pk_slope = float(slopes[pk_i])
                                pk_d = s_lo + 0.5 * (float(dists[pk_i]) + float(dists[pk_i + w_step]))
                                # Check current interval slope vs crisp nearby ledge (>= 35 m/km!)
                                cur_mask = (s_lo + dists[:-w_step] >= lo - 5.0) & (s_lo + dists[w_step:] <= hi + 5.0)
                                cur_max = float(slopes[cur_mask].max()) if cur_mask.any() else 0.0
                                shift = pk_d - 0.5 * (lo + hi)
                                if pk_slope >= 35.0 and pk_slope >= 1.5 * max(8.0, cur_max) and 12.0 <= abs(shift) <= 90.0:
                                    new_lo = max(min_d, lo + shift)
                                    new_hi = min(max_d, hi + shift)
                                    if new_hi - new_lo >= 20.0:
                                        lo, hi = new_lo, new_hi
                                        moved_m = round(0.5 * (lo + hi) - center_d, 1)
                                        flags.append(f"moved_to_lidar_drop:{shift:+.0f}m")
                                        snapped_lidar = True
                except Exception:
                    pass

    # 2b. Sample local whitewater along ±110 m (strictly bounded by neighbour bounds so zero leapfrogging!)
    if not override.get("keep") and not snapped_lidar and span <= 600.0:
        search_lo = max(min_d, lo - 110.0)
        search_hi = min(max_d, hi + 110.0)
        if search_hi - search_lo >= 35.0:
            win_ln = substring(channel_ref, search_lo, search_hi)
            if isinstance(win_ln, LineString) and win_ln.length >= 30.0:
                xs = [c[0] for c in win_ln.coords]
                ys = [c[1] for c in win_ln.coords]
                try:
                    sw = SatWater(min(xs) - 140.0, min(ys) - 140.0, max(xs) + 140.0, max(ys) + 140.0, epsg=epsg)
                    dists, wvals = sw.white_profile_along(win_ln, step_m=5.0)
                    if sw.sees_white and wvals.max() >= 0.25:
                        in_cur = (dists >= (lo - search_lo)) & (dists <= (hi - search_lo))
                        cur_mean = float(wvals[in_cur].mean()) if in_cur.any() else 0.0
                        ww_share = round(cur_mean, 3)
                        if span <= 150.0 and cur_mean < 0.12 and wvals.max() >= 0.35:
                            pk_d = search_lo + float(dists[int(np.argmax(wvals))])
                            shift = pk_d - 0.5 * (lo + hi)
                            if 25.0 <= abs(shift) <= 95.0 and min_d <= lo + shift and hi + shift <= max_d:
                                lo = max(min_d, lo + shift)
                                hi = min(max_d, hi + shift)
                                moved_m = round(shift, 1)
                                flags.append(f"moved_to_white_water:{shift:+.0f}m")
                except Exception:
                    pass

    if labelled_len and labelled_len >= 40.0:
        ratio = (hi - lo) / labelled_len
        if ratio < 0.4 or ratio > 2.5:
            flags.append("length_differs")

    return lo, hi, {"flags": flags, "moved_m": moved_m, "whitewater_share": ww_share}


def _subtract_intervals(lo: float, hi: float, holes: list[tuple[float, float]], min_piece_m: float = 15.0) -> list[tuple[float, float]]:
    """Subtract a sorted list of `[glo, ghi]` holes from `[lo, hi]` and return remaining confirmed pieces."""
    pieces = [(lo, hi)]
    for glo, ghi in holes:
        nxt: list[tuple[float, float]] = []
        for a, b in pieces:
            if ghi <= a + 1e-3 or glo >= b - 1e-3:
                nxt.append((a, b))
            else:
                if glo - a >= min_piece_m:
                    nxt.append((a, glo))
                if b - ghi >= min_piece_m:
                    nxt.append((ghi, b))
        pieces = nxt
    return pieces


def _is_tributary_hint(r: dict[str, Any], median_dist_ref: float) -> bool:
    if r.get("is_tributary"):
        return True
    txt = f"{r.get('raw_label', '')} {r.get('bank_notes', '')} {r.get('name', '')}".lower()
    if any(w in txt for w in ("tributary", "affluent", "ruisseau", "rivière du ", "riviere du ", "creek")):
        return median_dist_ref > 80.0
    return median_dist_ref > 260.0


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

    main_drafts: list[dict[str, Any]] = []
    off_rows: list[tuple[dict[str, Any], LineString, str, str, dict[str, Any], list[str]]] = []

    for r in ann.get("rapids") or []:
        rid = r["id"]
        ov = overrides.get(rid, {})
        hatch_pts = r.get("hatch_pts_utm") or []
        leader_pts = r.get("leader_pts_utm") or []
        pts = hatch_pts if len(hatch_pts) >= 2 else (leader_pts or hatch_pts or ([r["anchor_utm"]] if r.get("anchor_utm") else []))
        if not pts and not ov.get("coords") and not ov.get("arm_trace"):
            continue

        # Custom reviewer polyline override (`action=coords` or `action=arm_trace`) always wins!
        if ov.get("coords"):
            geom = LineString(ov["coords"])
            rel = ov.get("relation") or ("alternate_arm" if r.get("is_alternate_arm") else "side_channel")
            off_rows.append((r, geom, "hand_coords", rel, ov, ["placed_by_hand"]))
            continue
        if ov.get("arm_trace"):
            geom, gsrc, xflags = _trace_local_arm_rapid(ov["arm_trace"], epsg=epsg, fallback_len_m=float(r.get("labelled_length_m") or 80.0))
            rel = ov.get("relation") or ("alternate_arm" if r.get("is_alternate_arm") else "side_channel")
            off_rows.append((r, geom, gsrc, rel, ov, ["placed_by_hand"] + xflags))
            continue

        pt_objs = [Point(p[0], p[1]) for p in pts]
        ep_dists_ref = [channel_ref.distance(pt) for pt in pt_objs]
        median_dist_ref = float(np.median(ep_dists_ref))
        ds = [channel_ref.project(pt) for pt in pt_objs]
        mark_lo, mark_hi = min(ds), max(ds)
        mid_d = 0.5 * (mark_lo + mark_hi)

        # Measure how much of [mark_lo, mark_hi] falls strictly inside a route_gap
        span_m = max(1.0, mark_hi - mark_lo)
        confirmed_pieces = _subtract_intervals(mark_lo, mark_hi, gap_intervals, min_piece_m=10.0) if mark_hi > mark_lo + 1.0 else (
            [] if any(glo <= mid_d <= ghi for glo, ghi in gap_intervals) else [(mid_d, mid_d)]
        )
        in_gap_only = len(confirmed_pieces) == 0 or (any(glo <= mid_d <= ghi for glo, ghi in gap_intervals) and (sum(b - a for a, b in confirmed_pieces) / span_m) < 0.30)

        forced_rel = ov.get("relation")
        is_alt = bool(r.get("is_alternate_arm") or ov.get("side_channel") or forced_rel in ("alternate_arm", "side_channel", "tributary"))

        if forced_rel != "main_route" and (is_alt or median_dist_ref > 220.0):
            geom, gsrc, xflags = _trace_local_arm_rapid(pts, epsg=epsg, fallback_len_m=float(r.get("labelled_length_m") or 80.0))
            if forced_rel:
                rel = forced_rel
            elif _is_tributary_hint(r, median_dist_ref):
                rel = "tributary"
            elif r.get("is_alternate_arm"):
                rel = "alternate_arm"
            else:
                rel = "side_channel"
            off_rows.append((r, geom, gsrc, rel, ov, xflags))
        elif in_gap_only:
            # Falls strictly inside an explicit route_gaps hole: NEVER drop, trace locally as `in_route_gap`!
            if len(pts) >= 2:
                geom, gsrc, xflags = _trace_local_arm_rapid(pts, epsg=epsg, fallback_len_m=float(r.get("labelled_length_m") or 80.0))
            else:
                half = max(20.0, float(r.get("labelled_length_m") or 40.0) / 2.0)
                sub_g = substring(channel_ref, max(0.0, mid_d - half), min(channel_ref.length, mid_d + half))
                if isinstance(sub_g, LineString) and sub_g.length >= 10.0:
                    geom, gsrc, xflags = sub_g, "in_gap_channel_ref", []
                else:
                    geom, gsrc, xflags = _trace_local_arm_rapid(pts, epsg=epsg, fallback_len_m=float(r.get("labelled_length_m") or 40.0))
            off_rows.append((r, geom, gsrc, "in_route_gap", ov, xflags))
        else:
            main_drafts.append(
                {
                    "r": r,
                    "ov": ov,
                    "mark_lo": mark_lo,
                    "mark_hi": mark_hi,
                }
            )

    # 1b. Merge identical multi-sheet continuations (up to 650 m inter-sheet gap!) BEFORE snapping
    # ONLY merge extended/labelled multi-hundred-meter suites — NEVER fuse distinct unlabelled
    # single-tick 'RI' rapids 500 m apart across a sheet border (fixes Bonaventure R07-064 bug!)
    main_drafts.sort(key=lambda d: d["mark_lo"])
    merged_drafts: list[dict[str, Any]] = []
    for d in main_drafts:
        lbl = (d["r"].get("raw_label") or "").strip().lower()
        llen = d["r"].get("labelled_length_m")
        is_suite = bool((llen is not None and float(llen) >= 300.0) or "suite" in lbl or (d["mark_hi"] - d["mark_lo"]) >= 250.0)
        merged_into = False
        if is_suite:
            for prev in reversed(merged_drafts):
                if d["mark_lo"] - prev["mark_hi"] > 650.0:
                    break
                plbl = (prev["r"].get("raw_label") or "").strip().lower()
                pllen = prev["r"].get("labelled_length_m")
                p_is_suite = bool((pllen is not None and float(pllen) >= 300.0) or "suite" in plbl or (prev["mark_hi"] - prev["mark_lo"]) >= 250.0)
                if not p_is_suite:
                    continue
                same_label = (lbl and lbl == plbl) or (
                    llen and pllen and abs(float(llen) - float(pllen)) < 1.0 and float(llen) >= 1000.0 and prev["r"].get("grade") == d["r"].get("grade")
                )
                if same_label and int(d["r"]["sheet"]) != int(prev["r"]["sheet"]):
                    prev["mark_lo"] = min(prev["mark_lo"], d["mark_lo"])
                    prev["mark_hi"] = max(prev["mark_hi"], d["mark_hi"])
                    merged_into = True
                    break
        if not merged_into:
            merged_drafts.append(d)

    # 1c. Snap each rapid using guide marks + 1 m LiDAR ledge + whitewater (bounded by neighbours -> zero leapfrogging!)
    merged_drafts.sort(key=lambda d: 0.5 * (d["mark_lo"] + d["mark_hi"]))
    n_md = len(merged_drafts)
    for i, d in enumerate(merged_drafts):
        r = d["r"]
        center_d = 0.5 * (d["mark_lo"] + d["mark_hi"])
        # Neighbour bounds prevent auto-snapping past an adjacent distinct rapid!
        prev_c = 0.5 * (merged_drafts[i - 1]["mark_lo"] + merged_drafts[i - 1]["mark_hi"]) if i > 0 else 0.0
        next_c = 0.5 * (merged_drafts[i + 1]["mark_lo"] + merged_drafts[i + 1]["mark_hi"]) if i + 1 < n_md else channel_ref.length
        min_b = max(0.0, prev_c + 15.0) if i > 0 else 0.0
        max_b = min(channel_ref.length, next_c - 15.0) if i + 1 < n_md else channel_ref.length
        if min_b >= d["mark_lo"]:
            min_b = max(0.0, d["mark_lo"] - 25.0)
        if max_b <= d["mark_hi"]:
            max_b = min(channel_ref.length, d["mark_hi"] + 25.0)

        lo, hi, info = _snap_rapid_on_channel(
            channel_ref,
            center_d,
            d["mark_lo"],
            d["mark_hi"],
            r.get("labelled_length_m"),
            r.get("grade", ""),
            r.get("raw_label", ""),
            epsg,
            d["ov"],
            min_bound_d=min_b,
            max_bound_d=max_b,
            sample_lidar=sample_lidar,
        )
        d["center_d"] = center_d
        d["lo"] = lo
        d["hi"] = hi
        d["info"] = info

    # 1d. Enforce strict zero overlap across ALL main-route rapids — SPLITTING encompassing long suites
    # around nested shorter rapids instead of amputating their downstream half!
    merged_drafts.sort(key=lambda d: (d["lo"], -(d["hi"] - d["lo"])))
    split_drafts: list[dict[str, Any]] = []
    # First pass: split long suites strictly encompassing a shorter rapid
    queue = list(merged_drafts)
    i = 0
    while i < len(queue):
        cur = queue[i]
        did_split = False
        for j in range(i + 1, len(queue)):
            nxt = queue[j]
            if nxt["lo"] >= cur["hi"]:
                break
            cur_len = cur["hi"] - cur["lo"]
            nxt_len = nxt["hi"] - nxt["lo"]
            cur_hand = "placed_by_hand" in cur["info"]["flags"]
            # If `cur` completely surrounds shorter `nxt` with >= 30 m remaining on BOTH sides, split `cur`!
            if (not cur_hand) and cur_len > 2.2 * nxt_len and (nxt["lo"] - cur["lo"] >= 30.0) and (cur["hi"] - nxt["hi"] >= 30.0):
                tail = {
                    "r": dict(cur["r"]),
                    "ov": dict(cur["ov"]),
                    "mark_lo": cur["mark_lo"],
                    "mark_hi": cur["mark_hi"],
                    "center_d": cur["center_d"],
                    "lo": nxt["hi"],
                    "hi": cur["hi"],
                    "info": {"flags": list(cur["info"]["flags"]) + ["split_around_nested"], "moved_m": cur["info"].get("moved_m", 0.0), "whitewater_share": cur["info"].get("whitewater_share", 0.0)},
                    "part_suffix": "b",
                }
                cur["hi"] = nxt["lo"]
                cur["info"]["flags"] = list(cur["info"]["flags"]) + ["split_around_nested"]
                queue.append(tail)
                queue.sort(key=lambda d: (d["lo"], -(d["hi"] - d["lo"])))
                did_split = True
                break
        if not did_split:
            i += 1
    merged_drafts = queue

    # Second pass: trim remaining boundary overlaps cleanly
    merged_drafts.sort(key=lambda d: (d["lo"], d["hi"] - d["lo"]))
    for i in range(len(merged_drafts)):
        cur = merged_drafts[i]
        for j in range(i + 1, len(merged_drafts)):
            nxt = merged_drafts[j]
            if nxt["lo"] >= cur["hi"]:
                break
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

    # 1e. CLIP EVERY `main_route` rapid strictly around `gap_intervals` so ZERO rapids EVER bridge a route_gap!
    clipped_main: list[dict[str, Any]] = []
    if gap_intervals:
        for d in merged_drafts:
            pieces = _subtract_intervals(d["lo"], d["hi"], gap_intervals, min_piece_m=15.0)
            if not pieces:
                # Entire snapped interval fell inside a gap -> convert cleanly to `in_route_gap`!
                geom = substring(channel_ref, d["lo"], d["hi"])
                if isinstance(geom, LineString) and geom.length >= 10.0:
                    off_rows.append((d["r"], geom, "in_gap_channel_ref", "in_route_gap", d["ov"], list(d["info"].get("flags") or [])))
                continue
            for p_idx, (plo, phi) in enumerate(pieces):
                item = {
                    "r": dict(d["r"]),
                    "ov": dict(d["ov"]),
                    "mark_lo": d["mark_lo"],
                    "mark_hi": d["mark_hi"],
                    "center_d": d["center_d"],
                    "lo": plo,
                    "hi": phi,
                    "info": {
                        "flags": list(d["info"].get("flags") or []) + (["clipped_at_route_gap"] if (plo > d["lo"] + 1.0 or phi < d["hi"] - 1.0) else []),
                        "moved_m": d["info"].get("moved_m", 0.0),
                        "whitewater_share": d["info"].get("whitewater_share", 0.0),
                    },
                    "part_suffix": d.get("part_suffix", "") + ("" if p_idx == 0 else chr(ord("b") + p_idx - 1)),
                }
                clipped_main.append(item)
        main_drafts = clipped_main
    else:
        main_drafts = merged_drafts

    # Ensure unique IDs if any rapid split into two pieces around a gap or nested drop
    seen_ids: dict[str, int] = {}
    rapid_features: list[dict[str, Any]] = []

    def _unique_id(base_id: str, suffix: str = "") -> str:
        cand = f"{base_id}{suffix}"
        if cand not in seen_ids:
            seen_ids[cand] = 1
            return cand
        seen_ids[cand] += 1
        return f"{base_id}_p{seen_ids[cand]}"

    def finalize_rapid(r, geom: LineString, geom_source: str, rel: str, dist_m: float, info: dict, ov: dict, rid_override: str | None = None) -> dict[str, Any]:
        rid = rid_override or r["id"]
        flags = list(info.get("flags") or [])
        if rel != "main_route":
            flags.append(rel)
        if ov.get("open") or "open_question" in flags:
            flags.append("open_question")

        lidar_src = "not_sampled"
        lidar_drop = None
        lidar_slope = None
        lidar_max_slope = None
        if sample_lidar and geom.length >= 10.0:
            try:
                prof = sample_channel_elevation_profile(geom, epsg, step_m=5.0)
                if rel != "main_route" and prof.get("total_drop_m") is not None and float(prof["total_drop_m"]) < -0.35:
                    geom = LineString(list(geom.coords)[::-1])
                    prof = sample_channel_elevation_profile(geom, epsg, step_m=5.0)
                lidar_src = prof["source"]
                lidar_drop = prof["total_drop_m"]
                lidar_slope = prof["mean_slope_m_km"]
                lidar_max_slope = prof["max_local_slope_m_km"]
                lidar_profiles[rid] = prof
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

        c_d = float(info.get("center_d", dist_m))
        return {
            **prov,
            "id": rid,
            "sheet": int(r["sheet"]),
            "name": r.get("name", ""),
            "grade": r.get("grade", ""),
            "grade_raw": r.get("raw_label", ""),
            "labelled_length_m": r.get("labelled_length_m"),
            "geom_length_m": round(geom.length, 1),
            "dist_km": round(dist_m / 1000.0, 3),
            "marks_center_km": round(c_d / 1000.0, 4),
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
            "qa_status": "open" if (ov.get("open") or "open_question" in flags) else "first_pass",
            "geometry": geom,
        }

    for d in main_drafts:
        geom = substring(channel_ref, d["lo"], d["hi"])
        if not isinstance(geom, LineString) or geom.length < 5.0:
            continue
        info = dict(d["info"])
        info.update({"mark_lo": d["mark_lo"], "mark_hi": d["mark_hi"], "center_d": d["center_d"], "lo": d["lo"], "hi": d["hi"]})
        rid = _unique_id(d["r"]["id"], d.get("part_suffix", ""))
        rapid_features.append(finalize_rapid(d["r"], geom, "channel_segment", "main_route", d["lo"], info, d["ov"], rid_override=rid))

    for r, geom, gsrc, rel, ov, xflags in off_rows:
        dist_m = channel_ref.project(Point(r["anchor_utm"])) if r.get("anchor_utm") else channel_ref.project(geom.centroid)
        rid = _unique_id(r["id"])
        rapid_features.append(finalize_rapid(r, geom, gsrc, rel, dist_m, {"flags": xflags}, ov, rid_override=rid))

    def save_layer(rows: list[dict[str, Any]], filename: str) -> None:
        if rows:
            gdf = gpd.GeoDataFrame(rows, crs=f"EPSG:{epsg}")
            gdf.to_file(cache_ch / "features_utm.gpkg", layer=filename.replace(".geojson", ""), driver="GPKG")
            write_rfc7946_geojson(gdf, out_dir / filename)
        else:
            (out_dir / filename).write_text(json.dumps({"type": "FeatureCollection", "features": []}, indent=2) + "\n")

    save_layer(rapid_features, "rapids.geojson")

    # 2. Portages (normalized English bank!)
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
        bank = normalize_side(p.get("bank")) or _river_side(channel_ref, anc)
        portage_rows.append(
            {
                **prov,
                "id": p["id"],
                "sheet": int(p["sheet"]),
                "length_m": p.get("length_m"),
                "bank": bank,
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

    # 5. km markers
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
