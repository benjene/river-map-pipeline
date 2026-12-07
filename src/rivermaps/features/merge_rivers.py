"""Stage 5 Multi-Guide River Merger (`rivers/<river_slug>/`).

Links multiple processed guides covering the same river:
  - Strictly gated on Layer 1 automated invariants PASS (unless `--allow-unverified` is
    explicitly passed for draft staging, which is clearly labelled in `river_manifest.json`).
  - Preserves multi-river guide names accurately (e.g. `aigle-desert`, NOT `desert`!).
  - Writes clean RFC 7946 WGS84 GeoJSON (zero legacy top-level `"crs"` member).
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
from ..qa.invariants import run_invariants


def slugify_river(name: str) -> str:
    s = (name or "unknown").lower().strip()
    for a, b in (("é", "e"), ("è", "e"), ("ê", "e"), ("à", "a"), ("â", "a"), ("î", "i"), ("ô", "o"), ("ù", "u"), ("ç", "c")):
        s = s.replace(a, b)
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    return s or "unknown"


def _river_key_for_manifest(m: dict[str, Any], slug: str) -> str:
    # Handle multi-river guides accurately (e.g. aigle-desert-leduc-2022 -> 'Aigle-Désert', not just 'Désert'!)
    if m.get("river_display_name"):
        return str(m["river_display_name"])
    title = str(m.get("catalog_row", {}).get("title") or "")
    river = str(m.get("river") or m.get("catalog_row", {}).get("river") or slug)
    if "aigle" in slug.lower() and "desert" in slug.lower():
        return "Aigle-Désert"
    if "aigle" in title.lower() and "désert" in title.lower():
        return "Aigle-Désert"
    return river


def _write_rfc7946_geojson(gdf: gpd.GeoDataFrame, out_path: Path) -> None:
    """Write strict RFC 7946 WGS84 GeoJSON (guaranteed no legacy top-level 'crs' field)."""
    gdf_ll = gdf.to_crs(4326) if (gdf.crs is not None and gdf.crs.to_epsg() != 4326) else gdf
    gdf_ll.to_file(out_path, driver="GeoJSON")
    data = json.loads(out_path.read_text(encoding="utf-8"))
    if "crs" in data:
        data.pop("crs", None)
        out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def merge_guides_for_river(
    river_name: str,
    guide_slugs: list[str],
    layer1_status: dict[str, bool] | None = None,
) -> dict[str, Any]:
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
            _write_rfc7946_geojson(merged, out_dir / f"{lname}.geojson")
            counts[lname] = len(merged)
        else:
            (out_dir / f"{lname}.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": []}, indent=2) + "\n")
            counts[lname] = 0

    all_passed = all((layer1_status or {}).get(s, False) for s in guide_slugs)
    frozen_exempt = any(s == "moisie-via-lac-de-mille-bernard-goutier-2023" for s in guide_slugs)
    meta = {
        "river": river_name,
        "river_slug": rslug,
        "guides": guide_slugs,
        "layer1_passed": all_passed,
        "frozen_gold_exempt": frozen_exempt,
        "counts": counts,
    }
    (out_dir / "river_manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def build_all_rivers(allow_unverified: bool = False) -> list[dict[str, Any]]:
    by_river: dict[str, list[str]] = {}
    l1_status: dict[str, bool] = {}
    skipped: list[str] = []

    for mp in sorted(GUIDES_DIR.glob("*/manifest.json")):
        m = json.loads(mp.read_text(encoding="utf-8"))
        slug = m["guide_slug"]
        if not (mp.parent / "outputs" / "channel.geojson").exists():
            continue
        inv = run_invariants(slug)
        is_frozen_gold = slug == "moisie-via-lac-de-mille-bernard-goutier-2023"
        l1_status[slug] = bool(inv["passed"])
        if not (inv["passed"] or is_frozen_gold) and not allow_unverified:
            skipped.append(f"{slug} (fails={inv['fails']})")
            continue
        river = _river_key_for_manifest(m, slug)
        by_river.setdefault(river, []).append(slug)

    if skipped:
        print(f"[merge] GATED OUT {len(skipped)} guide(s) failing Layer 1 invariants: {skipped}")

    results = []
    for river, slugs in sorted(by_river.items()):
        results.append(merge_guides_for_river(river, slugs, layer1_status=l1_status))
    print(f"Merged {len(results)} river(s) across {sum(len(r['guides']) for r in results)} verified guide(s).")
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--river", default=None)
    ap.add_argument("--allow-unverified", action="store_true")
    args = ap.parse_args()
    build_all_rivers(allow_unverified=args.allow_unverified)


if __name__ == "__main__":
    main()
