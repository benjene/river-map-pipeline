"""Path and environment configuration for river-map-pipeline."""
from __future__ import annotations

import os
from pathlib import Path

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
