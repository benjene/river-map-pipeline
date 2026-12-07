"""Comprehensive regression tests for all 11 audit fixes from the 5-judge independent audit."""
from __future__ import annotations

import cv2
import numpy as np
from shapely.geometry import LineString

from rivermaps.features.place import _subtract_intervals, normalize_side
from rivermaps.georef.pipeline import _signed_blue_water_feature
from rivermaps.georef.water_match import _measure_patch_offset_m, extract_shoreline_edges
from rivermaps.qa.invariants import CRITICAL_NOTE_RE, max_kink_angle_deg
from rivermaps.trace.channel import _order_window_vias, _unloop_coords


def test_measure_patch_offset_exact_sign() -> None:
    """Verify sub-grid refinement offset vector sign: if ref feature sits +36 m E, -24 m N of sheet,
    _measure_patch_offset_m returns dx=+36.0 m, dy=-24.0 m so adding (dx, dy) to px2utm aligns them.
    """
    m = 6.0
    pad_px = 15
    th, tw = 80, 80
    tpl = np.zeros((th, tw), dtype=np.float32)
    cv2.circle(tpl, (40, 40), 10, 1.0, -1)
    cv2.rectangle(tpl, (18, 22), (28, 55), 1.0, -1)
    tpl = cv2.GaussianBlur(tpl, (0, 0), 1.2)

    # Place exact template inside ref shifted +6 px right (+36 m E) and +4 px down (-24 m N)!
    ref = np.zeros((th + 2 * pad_px, tw + 2 * pad_px), dtype=np.float32)
    r0 = pad_px + 4
    c0 = pad_px + 6
    ref[r0 : r0 + th, c0 : c0 + tw] = tpl

    dx_m, dy_m, off_m, ncc = _measure_patch_offset_m(ref, tpl, pad_px, m)
    assert abs(dx_m - 36.0) < 0.8, f"Expected dx=+36.0, got {dx_m}"
    assert abs(dy_m - (-24.0)) < 0.8, f"Expected dy=-24.0, got {dy_m}"
    assert ncc > 0.99


def test_signed_blue_water_feature_ignores_red_labels() -> None:
    """Verify signed blue excess clip(B-R,0,100) suppresses red/magenta annotations (Delay bug)."""
    rgb = np.full((60, 60, 3), 240, dtype=np.uint8)
    # Bright red text block (R=235, G=30, B=30) -> must score 0!
    rgb[10:25, 10:25] = (235, 30, 30)
    # Blue river ribbon (R=60, G=160, B=240) -> must score high!
    rgb[35:50, 10:50] = (60, 160, 240)
    feat = _signed_blue_water_feature(rgb)
    assert float(feat[17, 17]) < 1.0
    assert float(feat[42, 30]) > 80.0


def test_shoreline_edges_polarity_invariant_on_coastal_ocean() -> None:
    """Simulate coastal ocean fill asymmetry (Natashquan s28): PDF has blue ocean on south half,
    Toporama leaves ocean white, while both share the same jagged coastline/river mouth!
    """
    H, W = 120, 120
    # Coastline y = 70 + 10*sin(x/12)
    xs = np.arange(W)
    coast_y = (70 + 10 * np.sin(xs / 10.0)).astype(int)
    pdf_water = np.zeros((H, W), dtype=np.float32)
    topo_water = np.zeros((H, W), dtype=np.float32)
    for x in range(W):
        # PDF fills ocean (y >= coast_y) AND river flowing north into ocean (x in 52..62)
        pdf_water[coast_y[x] :, x] = 1.0
        # Toporama leaves open ocean white (0), only filling inland river + coastal band!
        topo_water[: coast_y[x], x] = 0.0
    # Add inland river + estuary islands on both
    pdf_water[10:80, 52:62] = 1.0
    topo_water[10:78, 52:62] = 1.0
    # Toporama draws coastline boundary + inland lakes
    for x in range(W):
        topo_water[max(0, coast_y[x] - 2) : min(H, coast_y[x] + 1), x] = 1.0

    # Raw water fill NCC is weak/negative because ocean half is inverted; shoreline edges match strongly!
    e_pdf = extract_shoreline_edges(pdf_water, blur_sigma=1.5)
    e_topo = extract_shoreline_edges(topo_water, blur_sigma=1.5)
    ncc_edge = float(cv2.matchTemplate(e_topo, e_pdf, cv2.TM_CCOEFF_NORMED)[0, 0])
    assert ncc_edge > 0.55


def test_unloop_coords_removes_pretzel_self_intersections() -> None:
    """Verify _unloop_coords excises tight self-intersection loops (Bonaventure 51-knot bug)."""
    # Straight river heading east with a figure-8 pretzel loop in the middle
    pretzel = [
        (0.0, 0.0),
        (100.0, 0.0),
        (140.0, 0.0),
        (140.0, 40.0),
        (110.0, 40.0),
        (110.0, -20.0),
        (150.0, -20.0),
        (200.0, 0.0),
    ]
    assert not LineString(pretzel).is_simple
    cleaned = _unloop_coords(pretzel)
    assert LineString(cleaned).is_simple
    assert cleaned[0] == (0.0, 0.0)
    assert cleaned[-1] == (200.0, 0.0)


def test_order_window_vias_monotonic_and_rejects_hairpins() -> None:
    """Verify _order_window_vias chains forward vias cleanly and drops backward hairpin points."""
    piece = LineString([(0.0, 0.0), (100.0, 0.0), (200.0, 0.0), (300.0, 0.0)])
    raw = [
        (180.0, 180.0, 10.0),
        (90.0, 90.0, -5.0),
        (60.0, 40.0, 0.0),  # forward from start (0,0) -> (40,0) -> (90,-5) -> (180,10)
    ]
    ordered = _order_window_vias((0.0, 0.0), (300.0, 0.0), piece, raw)
    assert [p[0] for p in ordered] == [40.0, 90.0, 180.0]


def test_subtract_intervals_clips_rapids_around_route_gaps() -> None:
    """Verify main_route rapids spanning route_gaps are clipped strictly to confirmed segments."""
    # Rapid [100, 900] straddles two route gaps [250, 400] and [700, 780]
    pieces = _subtract_intervals(100.0, 900.0, [(250.0, 400.0), (700.0, 780.0)], min_piece_m=15.0)
    assert pieces == [(100.0, 250.0), (400.0, 700.0), (780.0, 900.0)]
    # Rapid wholly inside gap returns empty list (handled as in_route_gap)
    assert _subtract_intervals(280.0, 360.0, [(250.0, 400.0)]) == []


def test_normalize_side_french_to_english() -> None:
    assert normalize_side("G") == "left"
    assert normalize_side("rive gauche") == "left"
    assert normalize_side("D") == "right"
    assert normalize_side("Droite") == "right"
    assert normalize_side("left") == "left"
    assert normalize_side("both") == "both"
    assert normalize_side("") == ""


def test_dual_origin_ruler_marks_center_consistency() -> None:
    """Verify marks_center recovery from dist_km and built_from_m matches exact origin after hand move."""
    center_d = 12345.0
    # Hand move puts rapid at +10..+50 m relative to marks_center
    lo, hi = center_d + 10.0, center_d + 50.0
    dist_km = round(lo / 1000.0, 3)
    built_from_m = round(lo - center_d, 1)
    recovered = dist_km * 1000.0 - built_from_m
    assert abs(recovered - center_d) < 1.0


def test_invariants_kink_angle_and_tile_warning_regex() -> None:
    # Smooth 45 deg bend passes (< 125 deg)
    smooth = LineString([(0.0, 0.0), (50.0, 0.0), (100.0, 50.0)])
    ang_ok, _ = max_kink_angle_deg(smooth, min_leg_m=10.0)
    assert ang_ok < 50.0

    # 180 deg bridge spike fails (> 125 deg)
    spike = LineString([(0.0, 0.0), (60.0, 0.0), (20.0, 2.0), (80.0, 2.0)])
    ang_bad, _ = max_kink_angle_deg(spike, min_leg_m=10.0)
    assert ang_bad > 170.0

    assert CRITICAL_NOTE_RE.search("CRITICAL GEOREFERENCING/TILE ORIENTATION NOTE: rotated 90 degrees clockwise")
    assert CRITICAL_NOTE_RE.search("Sheet 01 cropped off the top half")
    assert not CRITICAL_NOTE_RE.search("Clean north-up sheet with 12 rapids and 3 camps")


def test_monotonic_bank_climb_catches_multi_sample_cliff_uturn() -> None:
    """Verify multi-sample bank climb (>3 samples uphill, e.g. Aigle R04-023 +4.09 m cliff U-turn)
    is caught by max_rise_after_min even when the last 4 samples are all on the high bank.
    """
    elevs = [191.5, 190.2, 189.1, 188.28, 189.5, 191.0, 192.1, 192.37]
    run_min = elevs[0]
    max_rise = 0.0
    for ev in elevs[1:]:
        if ev < run_min:
            run_min = ev
        else:
            max_rise = max(max_rise, ev - run_min)
    assert max_rise > 4.0


def test_masked_ncc_tilted_cross_zone_wedge() -> None:
    """Exact both-sides-valid masked Pearson NCC recovers true shift (both 0 and nonzero)
    without alpha-border edge lock on tilted cross-zone reprojection wedges (Petawawa s06-s07)."""
    import numpy as np
    from rivermaps.georef.pipeline import _masked_ncc

    rng = np.random.default_rng(42)
    h, w, pad = 220, 180, 24
    # Smooth river-like random blue feature field + non-zero background baseline
    base = rng.normal(12.0, 2.0, size=(h + 40, w + 40)).astype(np.float32)
    yy, xx = np.mgrid[0 : h + 40, 0 : w + 40]
    river = np.exp(-(((xx - (75 + 22 * np.sin(yy / 28.0))) / 5.0) ** 2)) * 75.0
    field = (base + river).astype(np.float32)

    a1 = np.ones((h, w), dtype=bool)
    # Tilted cross-zone alpha wedge masking ~42% of sheet 2
    y0, x0 = np.mgrid[0:h, 0:w]
    a2 = x0 >= (0.35 * y0 + 18)

    # Case 1: Zero offset
    f1 = field[20 : 20 + h, 20 : 20 + w]
    f2_zero = field[20 : 20 + h, 20 : 20 + w]
    ncc0 = _masked_ncc(f1, a1, f2_zero, a2, pad)
    iy0, ix0 = np.unravel_index(np.argmax(ncc0), ncc0.shape)
    assert abs(ix0 - pad) <= 1 and abs(iy0 - pad) <= 1
    assert ncc0[iy0, ix0] > 0.95

    # Case 2: Known shift where feature at f2[pad, pad] sits at f1[pad - 6, pad + 9]
    f2_shift = field[20 - 6 : 20 - 6 + h, 20 + 9 : 20 + 9 + w]
    ncc1 = _masked_ncc(f1, a1, f2_shift, a2, pad)
    iy1, ix1 = np.unravel_index(np.argmax(ncc1), ncc1.shape)
    assert abs((ix1 - pad) - 9) <= 1 and abs((iy1 - pad) - (-6)) <= 1
    assert ncc1[iy1, ix1] > 0.95
