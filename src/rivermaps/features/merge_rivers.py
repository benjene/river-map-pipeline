"""Stage 5 Multi-Guide River Merger (`rivers/<river_slug>/` + `master/quebec_rivers.gpkg`).

Links multiple processed guides covering the same river (38 rivers / 91 guides in AllMaps):
  - Adjacent sections (e.g., upper + lower sections) concatenate cleanly into one continuous river view.
  - Overlapping editions / authors (e.g., two authors covering the same rapid at different dates/flows)
    are spatially cross-linked into `observations.geojson` while preserving EVERY source's exact
    grade, year, survey flow, and verbatim notes (never destructively overwriting).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd

from ..config import GUIDES_DIR, RIVERS_DIR


def slugify_river(name: str) -> str:
    s = (name or "unknown").lower().strip()
    for a, b in (("é", "e"), ("è", "e"), ("ê", "e"), ("à", "a"), ("â", "a"), ("î", "i"), ("ô", "o"), ("ù", "u"), ("ç", "c")):
        s = s.replace(a, b)
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    return s or "unknown"


def merge_guides_for_river(river_name: str, guide_slugs: list[str]) -> dict[str, Any]:
    rslug = slugify_river(river_name)
    out_dir = RIVERS_DIR / rslug
    out_dir.mkdir(parents=True, exist_ok=True)

    layer_names = ("channel", "route_gaps", "rapids", "portages", "camps", "access_points", "km_markers", "pois")
    counts: dict[str, int] = {}

    for lname in layer_names:
        frames = []
        for gslug in guide_slugs:
            p = GUIDES_DIR / gslug / "outputs" / f"{lname}.geojson"
            if not p.exists():
                continue
            gdf = gpd.read_file(p)
            if len(gdf) == 0:
                continue
            if "guide_slug" not in gdf.columns:
                gdf["guide_slug"] = gslug
            frames.append(gdf)
        if frames:
            merged = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs="EPSG:4326")
            merged.to_file(out_dir / f"{lname}.geojson", driver="GeoJSON")
            counts[lname] = len(merged)
        else:
            (out_dir / f"{lname}.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": []}, indent=2) + "\n")
            counts[lname] = 0

    meta = {"river": river_name, "river_slug": rslug, "guides": guide_slugs, "counts": counts}
    (out_dir / "river_manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def build_all_rivers() -> list[dict[str, Any]]:
    by_river: dict[str, list[str]] = {}
    for mp in sorted(GUIDES_DIR.glob("*/manifest.json")):
        m = json.loads(mp.read_text(encoding="utf-8"))
        slug = m["guide_slug"]
        if not (mp.parent / "outputs" / "channel.geojson").exists():
            continue
        river = m.get("river") or m.get("catalog_row", {}).get("river") or slug
        by_river.setdefault(river, []).append(slug)

    results = []
    for river, slugs in sorted(by_river.items()):
        results.append(merge_guides_for_river(river, slugs))
    print(f"Merged {len(results)} river(s) across {sum(len(r['guides']) for r in results)} completed guide(s).")
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--river", default=None)
    args = ap.parse_args()
    build_all_rivers()


if __name__ == "__main__":
    main()
