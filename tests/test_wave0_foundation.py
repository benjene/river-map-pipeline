"""Wave 0 foundation regression tests: datum NTv2 shift, catalog parsing, Moisie Gold #1."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
from pyproj import Transformer

from rivermaps.catalog import guess_author, parse_length_km
from rivermaps.config import CATALOG_DIR, GUIDES_DIR
from rivermaps.georef.affine import (
    aff_apply,
    aff_compose,
    aff_invert,
    fit_affine_lsq,
    lonlat_to_nts,
    nts_to_bbox,
)
from rivermaps.georef.grid_detector import detect_grid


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


def test_nts_roundtrip_and_affine_math() -> None:
    # Oak Bay / Assemetquagan mouth (22B02) and Moisie Rim Canyon (23B14)
    for code in ("22B/02", "22B07", "23B14", "34A/13", "31K01"):
        min_lon, min_lat, max_lon, max_lat = nts_to_bbox(code)
        assert max_lon - min_lon == 0.5
        assert max_lat - min_lat == 0.25
        cx, cy = 0.5 * (min_lon + max_lon), 0.5 * (min_lat + max_lat)
        norm = code.replace("/", "").upper()
        assert lonlat_to_nts(cx, cy) == norm

    aff = [8.45, -0.12, 0.14, -8.43, 650000.0, 5700000.0]
    inv = aff_invert(aff)
    ident = aff_compose(aff, inv)
    assert np.allclose(ident, [1, 0, 0, 1, 0, 0], atol=1e-9)
    pts = np.array([[0.0, 0.0], [100.0, 0.0], [0.0, 200.0], [100.0, 200.0]])
    dst = np.array([aff_apply(aff, x, y) for x, y in pts])
    fit, res = fit_affine_lsq(pts, dst)
    assert np.allclose(fit, aff, atol=1e-6)
    assert res.max() < 1e-6


def test_synthetic_tilted_blue_grid_detector() -> None:
    """Verify generalized grid detector recovers a +2.1 deg tilted pale-blue 150 px grid."""
    import cv2

    H, W = 1200, 1000
    img = np.full((H, W, 3), 248, dtype=np.uint8)
    # Draw a pale-blue lake fill blob (must NOT fool high-pass blue detector)
    cv2.circle(img, (450, 550), 140, (195, 225, 245), -1)
    # Draw crisp thin pale-blue 150 px grid lines (RGB ~ 140, 185, 225)
    for x in range(100, W, 150):
        cv2.line(img, (x, 0), (x, H), (140, 185, 225), 2)
    for y in range(100, H, 150):
        cv2.line(img, (0, y), (W, y), (140, 185, 225), 2)
    # Rotate by -2.1 deg (so detector must apply ~+2.1 deg CCW to level it)
    M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), -2.1, 1.0)
    tilted = cv2.warpAffine(img, M, (W, H), borderValue=(248, 248, 248))

    res = detect_grid(tilted, mode="auto")
    assert res["ok"], res
    assert res["mode"] == "blue"
    assert abs(res["tilt_deg"] - 2.1) < 0.2
    assert abs(res["spacing_v"] - 150.0) < 1.5
    assert abs(res["spacing_h"] - 150.0) < 1.5
    assert res["rms_v"] < 1.0 and res["rms_h"] < 1.0


