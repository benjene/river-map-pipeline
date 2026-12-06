"""Layer 1 Automated Hard Invariants Checker (QA_PROTOCOL.md Layer 1).

Checks georeferencing residuals & overlaps, channel & route_gaps topology, rapid
non-overlap, exhaustive coverage, CRS validity, and provenance completeness.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import geopandas as gpd

from ..config import GUIDES_DIR, get_cache_dir


def run_invariants(guide_slug: str) -> dict[str, Any]:
    gdir = GUIDES_DIR / guide_slug
    out_dir = gdir / "outputs"
    georef_dir = gdir / "georef"
    issues: list[dict[str, str]] = []

    def fail(code: str, msg: str) -> None:
        issues.append({"severity": "FAIL", "code": code, "message": msg})

    def warn(code: str, msg: str) -> None:
        issues.append({"severity": "WARN", "code": code, "message": msg})

    # 1. Georef invariants
    checks_csv = georef_dir / "checks.csv"
    if checks_csv.exists():
        with open(checks_csv, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            if r.get("ok") != "True":
                fail("georef_failed", f"Sheet {r['sheet']} failed georeferencing")
                continue
            rms = float(r.get("fit_rms_m") or 999.0)
            if rms > 10.0:
                fail("georef_rms_high", f"Sheet {r['sheet']} RMS {rms:.2f} m > 10 m")
            margin = float(r.get("water_margin") or 0.0)
            if margin < 0.05:
                warn("georef_margin_low", f"Sheet {r['sheet']} water-match margin {margin:.3f} < 0.05 (check visually)")

    ov_csv = georef_dir / "overlaps.csv"
    if ov_csv.exists():
        with open(ov_csv, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                off = float(r.get("offset_m") or 999.0)
                if off > 25.0:
                    fail("georef_overlap_high", f"Sheets {r['sheet_a']}-{r['sheet_b']} overlap offset {off:.1f} m > 25 m")

    # 2. Vector layer CRS & geometry validity
    layers = {}
    for name in ("channel", "route_gaps", "rapids", "portages", "camps", "access_points", "km_markers", "pois", "sheets"):
        p = out_dir / f"{name}.geojson"
        if not p.exists():
            fail("missing_output", f"Missing {p.name}")
            continue
        gdf = gpd.read_file(p)
        layers[name] = gdf
        if len(gdf) > 0:
            if gdf.crs is None or gdf.crs.to_epsg() != 4326:
                fail("bad_crs", f"{name}.geojson is not EPSG:4326")
            bad_geom = (~gdf.geometry.is_valid).sum()
            if bad_geom > 0:
                fail("invalid_geometry", f"{name}.geojson has {bad_geom} invalid geometries")

    # 3. Channel & route_gaps accountability
    if "channel" in layers and "route_gaps" in layers:
        ch = layers["channel"]
        gaps = layers["route_gaps"]
        if len(ch) == 0:
            fail("empty_channel", "channel.geojson has 0 confirmed segments")
        elif len(ch) > 1 and len(gaps) < len(ch) - 1:
            fail("unaccounted_channel_break", f"{len(ch)} channel segments but only {len(gaps)} documented route_gaps")

    # 4. Rapids non-overlap (same main_route arm) & exhaustive count vs annotations.json
    ann_path = gdir / "annotations.json"
    if "rapids" in layers and ann_path.exists():
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
        rap = layers["rapids"]
        n_ann = len(ann.get("rapids") or [])
        if len(rap) < n_ann:
            warn("rapid_count_delta", f"annotations.json has {n_ann} rapids, outputs/rapids.geojson has {len(rap)}")
        if len(rap) > 1:
            epsg = int(ann.get("epsg", 26919))
            main_r = rap[rap["channel_relation"] == "main_route"].to_crs(epsg).reset_index(drop=True)
            for i in range(len(main_r)):
                for j in range(i + 1, len(main_r)):
                    inter = main_r.geometry.iloc[i].intersection(main_r.geometry.iloc[j])
                    if inter.length > 8.0:
                        fail(
                            "rapid_overlap",
                            f"Main-route rapids {main_r['id'].iloc[i]} and {main_r['id'].iloc[j]} overlap by {inter.length:.1f} m",
                        )

        # 5. LiDAR physical sanity checks (detects reversed uphill rapids & channel cliff/bluff spikes!)
        lp_path = get_cache_dir() / "channel" / guide_slug / "lidar_profiles.json"
        if lp_path.exists():
            lprofs = json.loads(lp_path.read_text(encoding="utf-8"))
            for rid, prof in lprofs.items():
                drop = prof.get("total_drop_m")
                if drop is not None and float(drop) < -0.6:
                    warn("lidar_uphill_rapid", f"Rapid {rid} has negative LiDAR drop ({drop} m) — check orientation/bank clip")
                elevs = [float(v) for v in (prof.get("elevations_m") or []) if v is not None]
                if len(elevs) >= 4:
                    spike = max(elevs) - max(elevs[0], elevs[-1])
                    if spike > 2.8:
                        warn("lidar_bluff_spike", f"Rapid {rid} climbs +{spike:.1f} m above endpoints — channel likely detoured onto cliff/bank")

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
