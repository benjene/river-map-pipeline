"""Path and environment configuration for river-map-pipeline."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = REPO_ROOT / "catalog"
GUIDES_DIR = REPO_ROOT / "guides"
RIVERS_DIR = REPO_ROOT / "rivers"
DOCS_DIR = REPO_ROOT / "docs"
PROMPTS_DIR = REPO_ROOT / "prompts"


def get_allmaps_dir() -> Path:
    """Return directory containing source Cartes Plein Air PDFs."""
    env = os.environ.get("ALLMAPS_DIR")
    if env:
        return Path(env)
    sibling = REPO_ROOT.parent / "MoisieMaps" / "AllMaps"
    if sibling.exists():
        return sibling
    return REPO_ROOT / "data_cache" / "AllMaps"


def get_cache_dir() -> Path:
    """Return local heavy binary cache dir (GeoTIFFs, imagery, LiDAR, GRHQ, review PNGs)."""
    env = os.environ.get("RIVERMAPS_CACHE_DIR")
    if env:
        p = Path(env)
    else:
        p = REPO_ROOT / "data_cache"
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_rfc7946_geojson(gdf: Any, out_path: Path) -> None:
    """Write strict RFC 7946 WGS84 GeoJSON (guaranteed EPSG:4326 and ZERO legacy top-level 'crs')."""
    gdf_ll = gdf.to_crs(4326) if (gdf.crs is not None and gdf.crs.to_epsg() != 4326) else gdf
    gdf_ll.to_file(out_path, driver="GeoJSON")
    data = json.loads(out_path.read_text(encoding="utf-8"))
    if "crs" in data:
        data.pop("crs", None)
        out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
