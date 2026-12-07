"""Convert blind Visual QA JSON reviews (`reviews_<tag>.json`) into clean, auditable
override CSVs (`channel_via.csv`, `route_gaps.csv`, `rapid_lines.csv`), refresh `qa_report.md`,
and enforce the strict `qa_status` lifecycle (`first_pass` -> `checked` ONLY after clean post-override QA).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import geopandas as gpd

from ..config import GUIDES_DIR, get_cache_dir, write_rfc7946_geojson
from .invariants import run_invariants


def apply_qa_reviews(guide_slug: str, run_tag: str, include_medium: bool = True) -> dict[str, Any]:
    gdir = GUIDES_DIR / guide_slug
    ov_dir = gdir / "overrides"
    ov_dir.mkdir(parents=True, exist_ok=True)
    qa_cache = get_cache_dir() / "qa" / guide_slug
    rev = json.loads((qa_cache / f"reviews_{run_tag}.json").read_text(encoding="utf-8"))
    ann = json.loads((gdir / "annotations.json").read_text(encoding="utf-8"))
    epsg = int(ann["epsg"])

    allowed_sev = {"high", "medium"} if include_medium else {"high"}

    vias: list[dict[str, Any]] = []
    gaps: list[dict[str, Any]] = []
    missing_feats: list[dict[str, Any]] = []

    via_path = ov_dir / "channel_via.csv"
    if via_path.exists():
        with open(via_path, encoding="utf-8") as f:
            vias = list(csv.DictReader(f))
    gap_path = ov_dir / "route_gaps.csv"
    if gap_path.exists():
        with open(gap_path, encoding="utf-8") as f:
            gaps = list(csv.DictReader(f))

    added_vias = 0
    added_gaps = 0

    def _has_near_via(e: float, n: float, tol: float = 25.0) -> bool:
        return any(math.hypot(float(v["easting"]) - e, float(v["northing"]) - n) < tol for v in vias)

    def _has_near_gap(se: float, sn: float, ee: float, en: float, tol: float = 80.0) -> bool:
        for g in gaps:
            gse, gsn, gee, gen = float(g["start_e"]), float(g["start_n"]), float(g["end_e"]), float(g["end_n"])
            same_dir = math.hypot(gse - se, gsn - sn) < tol and math.hypot(gee - ee, gen - en) < tol
            rev_dir = math.hypot(gse - ee, gsn - en) < tol and math.hypot(gee - se, gen - sn) < tol
            if same_dir or rev_dir:
                return True
        return False

    for r in rev.get("channel_reviews") or []:
        for fd in r.get("findings") or []:
            if fd.get("severity") not in allowed_sev:
                continue
            k = fd.get("kind")
            if k == "via" and fd.get("easting") is not None and fd.get("northing") is not None:
                ve, vn = round(float(fd["easting"]), 1), round(float(fd["northing"]), 1)
                if not _has_near_via(ve, vn):
                    vias.append(
                        {
                            "easting": ve,
                            "northing": vn,
                            "epsg": epsg,
                            "reason": f"[{run_tag}:{r['strip_id']}:{fd['severity']}] {fd['reason']}",
                        }
                    )
                    added_vias += 1
            elif k == "insert_gap" and all(fd.get(x) is not None for x in ("easting", "northing", "end_easting", "end_northing")):
                se, sn = round(float(fd["easting"]), 1), round(float(fd["northing"]), 1)
                ee, en = round(float(fd["end_easting"]), 1), round(float(fd["end_northing"]), 1)
                if not _has_near_gap(se, sn, ee, en):
                    gaps.append(
                        {
                            "start_e": se,
                            "start_n": sn,
                            "end_e": ee,
                            "end_n": en,
                            "epsg": epsg,
                            "reason": "unclear_alternate_paths",
                            "note": f"[{run_tag}:{r['strip_id']}] {fd['reason']}",
                        }
                    )
                    added_gaps += 1
            elif k == "missing_feature":
                missing_feats.append({"strip_id": r["strip_id"], **fd})

    if vias:
        with open(via_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["easting", "northing", "epsg", "reason"])
            w.writeheader()
            w.writerows(vias)
    if gaps:
        with open(gap_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["start_e", "start_n", "end_e", "end_n", "epsg", "reason", "note"])
            w.writeheader()
            w.writerows(gaps)

    # 2. Rapid line overrides (NEVER emit destructive no-op `side_channel,true` for `arm_fix`!)
    rap_rows: list[dict[str, Any]] = []
    rap_path = ov_dir / "rapid_lines.csv"
    if rap_path.exists():
        with open(rap_path, encoding="utf-8") as f:
            rap_rows = list(csv.DictReader(f))

    added_rap = 0
    for r in rev.get("rapid_reviews") or []:
        st = r.get("status")
        rid = r["rapid_id"]
        if st == "move":
            if r.get("from_m") is not None:
                rap_rows.append({"id": rid, "action": "from", "value": int(r["from_m"]), "reason": f"[{run_tag}] {r['reason']}"})
                added_rap += 1
            if r.get("to_m") is not None:
                rap_rows.append({"id": rid, "action": "to", "value": int(r["to_m"]), "reason": f"[{run_tag}] {r['reason']}"})
                added_rap += 1
        elif st == "open":
            rap_rows.append({"id": rid, "action": "open", "value": "true", "reason": f"[{run_tag}] {r['reason']}"})
            added_rap += 1
        elif st == "arm_fix":
            # Only write custom arm polyline when reviewer supplies explicit coordinates; otherwise flag open for manual trace!
            coords = r.get("arm_coords_utm")
            if coords and len(coords) >= 2:
                cstr = ";".join(f"{float(p[0]):.1f},{float(p[1]):.1f}" for p in coords)
                rap_rows.append({"id": rid, "action": "arm_trace", "value": cstr, "reason": f"[{run_tag}] {r['reason']}"})
                added_rap += 1
            else:
                rap_rows.append({"id": rid, "action": "open", "value": "true", "reason": f"[{run_tag}:arm_fix_needs_coords] {r['reason']}"})
                added_rap += 1
        elif st == "channel_fix" and r.get("channel_via_utm"):
            e, n = round(float(r["channel_via_utm"][0]), 1), round(float(r["channel_via_utm"][1]), 1)
            if not _has_near_via(e, n):
                vias.append({"easting": e, "northing": n, "epsg": epsg, "reason": f"[{run_tag}:{rid}] {r['reason']}"})
                added_vias += 1

    if rap_rows:
        with open(rap_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["id", "action", "value", "reason"])
            w.writeheader()
            w.writerows(rap_rows)
    if added_vias and vias:
        with open(via_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["easting", "northing", "epsg", "reason"])
            w.writeheader()
            w.writerows(vias)

    res = {
        "added_vias": added_vias,
        "added_gaps": added_gaps,
        "added_rapid_overrides": added_rap,
        "missing_features_flagged": missing_feats,
    }
    print(f"[{guide_slug}] Applied {run_tag} QA reviews -> {res}")
    return res


def certify_qa_status(guide_slug: str, verified_status: str = "checked") -> dict[str, Any]:
    """Promote `qa_status` from `first_pass` -> `checked` across a guide's GeoJSON outputs
    ONLY when Layer 1 automated invariants PASS with 0 FAILs (preserves `open` on open questions!).
    """
    inv = run_invariants(guide_slug)
    if not inv["passed"]:
        raise RuntimeError(f"Refusing to certify {guide_slug}: Layer 1 has {inv['fails']} FAIL(s)!")
    out_dir = GUIDES_DIR / guide_slug / "outputs"
    updated = {}
    for lname in ("channel", "rapids", "portages", "camps"):
        p = out_dir / f"{lname}.geojson"
        if not p.exists():
            continue
        gdf = gpd.read_file(p)
        if len(gdf) == 0 or "qa_status" not in gdf.columns:
            continue
        mask = gdf["qa_status"] != "open"
        gdf.loc[mask, "qa_status"] = verified_status
        write_rfc7946_geojson(gdf, p)
        updated[lname] = int(mask.sum())
    print(f"[{guide_slug}] Certified qa_status='{verified_status}' on {updated}")
    return updated


def write_qa_report(guide_slug: str, run_tags: list[str] | None = None) -> Path:
    gdir = GUIDES_DIR / guide_slug
    inv = run_invariants(guide_slug)
    georef_vqa = json.loads((gdir / "georef" / "visual_qa.json").read_text(encoding="utf-8")) if (gdir / "georef" / "visual_qa.json").exists() else []
    ch_sum_path = get_cache_dir() / "channel" / guide_slug / "channel_summary.json"
    ch_sum = json.loads(ch_sum_path.read_text(encoding="utf-8")) if ch_sum_path.exists() else {}

    qa_cache = get_cache_dir() / "qa" / guide_slug
    if run_tags is None:
        run_tags = sorted(p.stem.replace("reviews_", "") for p in qa_cache.glob("reviews_*.json")) if qa_cache.exists() else []

    lines = [
        f"# QA & Validation Report: `{guide_slug}`",
        "",
        f"- **Layer 1 Automated Invariants:** {'PASS' if inv['passed'] else 'FAIL'} (fails={inv['fails']}, warns={inv['warnings']})",
        f"- **Georef Blind Visual QA:** {sum(1 for g in georef_vqa if g['status']=='pass')}/{len(georef_vqa)} sheets passed",
        f"- **Traced Channel:** {ch_sum.get('total_km', '?')} km across {ch_sum.get('segments', '?')} confirmed segment(s), {ch_sum.get('route_gaps', '?')} explicit route gap(s), {ch_sum.get('windows_satellite_pct', '?')}% traced on ESRI satellite",
        f"- **Output Layer Counts:** `{inv['counts']}`",
        "",
    ]
    for tag in run_tags:
        rp = qa_cache / f"reviews_{tag}.json"
        if not rp.exists():
            continue
        rev = json.loads(rp.read_text(encoding="utf-8"))
        ch_r = rev.get("channel_reviews") or []
        rap_r = rev.get("rapid_reviews") or []
        lines.append(f"## Visual QA Round: `{tag}`")
        if ch_r:
            n_ok = sum(1 for r in ch_r if r["status"] == "ok")
            lines.append(f"- **Channel strips:** {n_ok}/{len(ch_r)} passed clean ({len(ch_r) - n_ok} with findings)")
        if rap_r:
            by_st: dict[str, int] = {}
            for r in rap_r:
                by_st[r["status"]] = by_st.get(r["status"], 0) + 1
            lines.append(f"- **Rapid cards ({len(rap_r)}):** {by_st}")
        lines.append("")

    if inv["issues"]:
        lines.append("## Automated Invariant Findings")
        for it in inv["issues"]:
            lines.append(f"- `[{it['severity']}]` **{it['code']}**: {it['message']}")
        lines.append("")

    out_md = gdir / "qa_report.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_md


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--guide", required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--high-only", action="store_true")
    ap.add_argument("--refresh-report", action="store_true")
    ap.add_argument("--certify", action="store_true")
    args = ap.parse_args()
    if args.tag:
        apply_qa_reviews(args.guide, args.tag, include_medium=not args.high_only)
    if args.certify:
        certify_qa_status(args.guide)
    write_qa_report(args.guide, [args.tag] if args.tag else None)


if __name__ == "__main__":
    main()
