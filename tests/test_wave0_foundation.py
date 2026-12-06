"""Wave 0 foundation regression tests: datum NTv2 shift, catalog parsing, Moisie Gold #1."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import geopandas as gpd
from pyproj import Transformer

from rivermaps.catalog import guess_author, parse_length_km
from rivermaps.config import CATALOG_DIR, GUIDES_DIR


def test_nad27_ntv2_shift_active() -> None:
    """Ensure PROJ applies real NTv2 Canadian NAD27->NAD83 shift (~220 m N), not 0 m ballpark."""
    t = Transformer.from_crs("EPSG:26719", "EPSG:26919", always_xy=True)
    x, y = t.transform(650000.0, 5600000.0)
    de = x - 650000.0
    dn = y - 5600000.0
    assert 30.0 < de < 60.0, f"Unexpected NAD27->NAD83 dE={de:.2f} m (ballpark fallback?)"
    assert 200.0 < dn < 245.0, f"Unexpected NAD27->NAD83 dN={dn:.2f} m (ballpark fallback?)"


def test_catalog_helpers() -> None:
    assert parse_length_km("62 km") == 62.0
    assert parse_length_km("du km 77 au 67,5 (9,5 km)") == 9.5
    assert parse_length_km("") is None
    assert guess_author("aigle-desert-leduc-2022.pdf", "") == "Charles Leduc"
    assert guess_author("circuit-de-canot-camping-2014-rf-papineau-labelle-2014.pdf", "") == "Réserve faunique / SEPAQ"


def test_corpus_scan_complete() -> None:
    scan_csv = CATALOG_DIR / "corpus_scan.csv"
    assert scan_csv.exists(), "Run rivermaps-scan first"
    with open(scan_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 389
    assert all(r["auto_family"] for r in rows)
    assert all(r["wave"] for r in rows)


def test_moisie_gold_benchmark_integrity() -> None:
    gold = GUIDES_DIR / "moisie-via-lac-de-mille-bernard-goutier-2023"
    assert (gold / "manifest.json").exists()
    manifest = json.loads((gold / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["guide_slug"] == "moisie-via-lac-de-mille-bernard-goutier-2023"
    assert manifest["qa_tier"] == "A"

    # Check 29 route georef JSONs + grid_labels.csv
    sheet_jsons = sorted((gold / "georef").glob("sheet*.json"))
    assert len(sheet_jsons) == 29
    assert (gold / "georef" / "grid_labels.csv").exists()

    # Check clean WGS84 GeoJSON outputs
    channel = gpd.read_file(gold / "outputs" / "channel.geojson")
    rapids = gpd.read_file(gold / "outputs" / "rapids.geojson")
    assert len(channel) >= 1
    assert len(rapids) == 127
    assert channel.crs is not None and channel.crs.to_epsg() == 4326
    assert rapids.crs is not None and rapids.crs.to_epsg() == 4326
    assert channel.geometry.is_valid.all()
    assert rapids.geometry.is_valid.all()
