"""Merge and deduplicate per-sheet/per-tile annotation extractions into canonical annotations.json."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def _dist(p1: list[float], p2: list[float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def _centroid(pts: list[list[float]] | None) -> list[float] | None:
    if not pts:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return [sum(xs) / len(xs), sum(ys) / len(ys)]


def _rapid_anchor(r: dict[str, Any]) -> list[float] | None:
    return _centroid(r.get("hatch_pts_utm")) or _centroid(r.get("leader_pts_utm")) or r.get("center_utm")


def merge_sheet_annotations(sheet_outputs: list[dict[str, Any]], guide_slug: str, epsg: int) -> dict[str, Any]:
    """Deduplicate overlapping tile/sheet features while keeping EVERY distinct feature."""
    merged: dict[str, list[dict[str, Any]]] = {
        "rapids": [],
        "km_markers": [],
        "camps": [],
        "portages": [],
        "access_points": [],
        "pois_hazards": [],
        "route_arrows": [],
    }
    notes: list[str] = []

    # 1. Rapids: dedupe if same/similar grade AND anchor within 180 m (sheet overlap zone!)
    for so in sheet_outputs:
        sheet = so.get("sheet")
        if so.get("sheet_notes"):
            notes.append(f"s{sheet:02d}: {so['sheet_notes']}")
        for r in so.get("rapids") or []:
            anc = _rapid_anchor(r)
            if not anc:
                continue
            r_copy = dict(r)
            r_copy["sheet"] = sheet
            r_copy["anchor_utm"] = [round(anc[0], 1), round(anc[1], 1)]
            dup = False
            for ex in merged["rapids"]:
                d = _dist(anc, ex["anchor_utm"])
                same_grade = (r_copy.get("grade") or "").upper() == (ex.get("grade") or "").upper()
                diff_sheet = r_copy["sheet"] != ex["sheet"]
                # Tighter dedupe (40 m) within same sheet so closely spaced Class III-IV drops stay distinct;
                # wider dedupe (120-220 m) across adjacent overlapping sheets.
                if (not diff_sheet and d < 40.0 and same_grade) or (diff_sheet and (d < 120.0 or (d < 220.0 and same_grade))):
                    # Keep whichever record has richer hatch_pts or longer raw_label
                    score_new = len(r_copy.get("hatch_pts_utm") or []) * 2 + len(r_copy.get("leader_pts_utm") or [])
                    score_ex = len(ex.get("hatch_pts_utm") or []) * 2 + len(ex.get("leader_pts_utm") or [])
                    if score_new > score_ex:
                        ex.update(r_copy)
                    dup = True
                    break
            if not dup:
                merged["rapids"].append(r_copy)

        # 2. km_markers: dedupe by exact km value (keep closer/first, average if within 200 m)
        for km in so.get("km_markers") or []:
            pt = km.get("pt_utm")
            val = km.get("km")
            if pt is None or val is None:
                continue
            km_copy = dict(km)
            km_copy["sheet"] = sheet
            dup = False
            for ex in merged["km_markers"]:
                if abs(float(ex["km"]) - float(val)) < 0.05 and _dist(pt, ex["pt_utm"]) < 400.0:
                    dup = True
                    break
            if not dup:
                merged["km_markers"].append(km_copy)

        # 3. Point layers (camps, access_points, pois_hazards): dedupe within 120 m across sheets
        for key, tol in (("camps", 120.0), ("access_points", 150.0), ("pois_hazards", 150.0)):
            for item in so.get(key) or []:
                pt = item.get("pt_utm")
                if not pt:
                    continue
                ic = dict(item)
                ic["sheet"] = sheet
                dup = False
                for ex in merged[key]:
                    if _dist(pt, ex["pt_utm"]) < tol:
                        if len(ic.get("notes") or "") > len(ex.get("notes") or ""):
                            ex.update(ic)
                        dup = True
                        break
                if not dup:
                    merged[key].append(ic)

        # 4. Portages: dedupe by start/midpoint within 180 m
        for p in so.get("portages") or []:
            anc = p.get("start_utm") or _centroid(p.get("trail_pts_utm"))
            if not anc:
                continue
            pc = dict(p)
            pc["sheet"] = sheet
            pc["anchor_utm"] = [round(anc[0], 1), round(anc[1], 1)]
            dup = False
            for ex in merged["portages"]:
                if _dist(anc, ex["anchor_utm"]) < 180.0:
                    if len(pc.get("trail_pts_utm") or []) > len(ex.get("trail_pts_utm") or []):
                        ex.update(pc)
                    dup = True
                    break
            if not dup:
                merged["portages"].append(pc)

        for arr in so.get("route_arrows") or []:
            ac = dict(arr)
            ac["sheet"] = sheet
            merged["route_arrows"].append(ac)

    # Assign stable sequential IDs
    for idx, r in enumerate(merged["rapids"], start=1):
        r["id"] = f"R{int(r['sheet']):02d}-{idx:03d}"
    for idx, c in enumerate(merged["camps"], start=1):
        c["id"] = f"C{int(c['sheet']):02d}-{idx:03d}"
    for idx, p in enumerate(merged["portages"], start=1):
        p["id"] = f"P{int(p['sheet']):02d}-{idx:03d}"
    for idx, a in enumerate(merged["access_points"], start=1):
        a["id"] = f"A{int(a['sheet']):02d}-{idx:03d}"
    for idx, o in enumerate(merged["pois_hazards"], start=1):
        o["id"] = f"O{int(o['sheet']):02d}-{idx:03d}"

    return {
        "guide_slug": guide_slug,
        "epsg": epsg,
        "counts": {k: len(v) for k, v in merged.items()},
        "sheet_notes": notes,
        **merged,
    }
