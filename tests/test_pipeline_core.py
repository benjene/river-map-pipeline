"""Unit tests for Stage 2 reconciliation, Stage 3 ambiguity gaps, and Stage 4 river-side math."""
from __future__ import annotations

from shapely.geometry import LineString, Point
import numpy as np

from rivermaps.extract.reconcile import merge_sheet_annotations
from rivermaps.features.place import _river_side
from rivermaps.trace.channel import _apply_route_gaps, _order_km_markers
from rivermaps.trace.satwater import _detect_bare_bars


def test_merge_sheet_annotations_deduplicates_overlap_and_preserves_alt_arms() -> None:
    s1 = {
        "sheet": 1,
        "rapids": [
            {"raw_label": "RII 200m", "grade": "RII", "leader_pts_utm": [[315000, 5380000]], "hatch_pts_utm": [[315010, 5380050], [315020, 5379850]]},
            {"raw_label": "Chute", "grade": "Chute", "leader_pts_utm": [[315300, 5379950]], "hatch_pts_utm": [], "is_alternate_arm": True},
        ],
        "km_markers": [{"km": 90, "pt_utm": [315000, 5380200]}],
        "camps": [{"code": "GA", "pt_utm": [315050, 5380100], "notes": "good"}],
        "portages": [],
        "access_points": [],
        "pois_hazards": [],
        "sheet_notes": "clean",
    }
    # Sheet 2 overlaps sheet 1 and repeats RII 200m + km 90 within overlap tolerance
    s2 = {
        "sheet": 2,
        "rapids": [
            {"raw_label": "RII 200m", "grade": "RII", "leader_pts_utm": [[315015, 5379960]], "hatch_pts_utm": []},
            {"raw_label": "RIII 100m", "grade": "RIII", "leader_pts_utm": [[315000, 5378000]], "hatch_pts_utm": []},
        ],
        "km_markers": [{"km": 90, "pt_utm": [315020, 5380210]}, {"km": 85, "pt_utm": [315000, 5375200]}],
        "camps": [{"code": "GA", "pt_utm": [315060, 5380110], "notes": "good beach camp"}],
        "portages": [],
        "access_points": [],
        "pois_hazards": [],
        "sheet_notes": "",
    }
    merged = merge_sheet_annotations([s1, s2], "test-guide", 26920)
    # RII 200m deduped (keeping richer hatch_pts from s1), Chute alt arm preserved, RIII kept -> 3 rapids total!
    assert merged["counts"]["rapids"] == 3
    assert merged["counts"]["km_markers"] == 2
    assert merged["counts"]["camps"] == 1
    assert merged["camps"][0]["notes"] == "good beach camp"
    rii = [r for r in merged["rapids"] if r["grade"] == "RII"][0]
    assert len(rii["hatch_pts_utm"]) == 2

    # Same-sheet close rapids (80 m apart, different drops) must NOT be collapsed!
    dense = {
        "sheet": 1,
        "rapids": [
            {"raw_label": "R3 50m", "grade": "R3", "leader_pts_utm": [[315000, 5380000]], "hatch_pts_utm": []},
            {"raw_label": "R3 40m", "grade": "R3", "leader_pts_utm": [[315000, 5379920]], "hatch_pts_utm": []},
        ],
        "km_markers": [], "camps": [], "portages": [], "access_points": [], "pois_hazards": [], "sheet_notes": "",
    }
    assert merge_sheet_annotations([dense], "dense-creek", 26919)["counts"]["rapids"] == 2


def test_apply_route_gaps_carves_documented_holes() -> None:
    # 1000 m straight north-to-south river channel
    ch = LineString([(315000.0, 5380000.0), (315000.0, 5379000.0)])
    gaps_spec = [
        {"start": (315000.0, 5379700.0), "end": (315000.0, 5379450.0), "reason": "ambiguous_island_split", "note": "two equal arms"}
    ]
    segs, gaps = _apply_route_gaps(ch, gaps_spec)
    assert len(segs) == 2
    assert len(gaps) == 1
    assert abs(segs[0]["geometry"].length - 300.0) < 1.0
    assert abs(segs[1]["geometry"].length - 450.0) < 1.0
    assert abs(gaps[0]["approx_length_m"] - 250.0) < 1.0
    assert gaps[0]["reason"] == "ambiguous_island_split"


def test_river_side_left_and_right() -> None:
    # River flows due south: (0, 1000) -> (0, 0)
    # Facing downstream (south): river LEFT is east (+x), river RIGHT is west (-x)!
    ch = LineString([(0.0, 1000.0), (0.0, 0.0)])
    assert _river_side(ch, Point(50.0, 500.0)) == "left"
    assert _river_side(ch, Point(-50.0, 500.0)) == "right"


def test_terminal_estuary_route_gap_has_empty_before_segment_id() -> None:
    ch = LineString([(315000.0, 5380000.0), (315000.0, 5379000.0)])
    gaps_spec = [
        {"start": (315000.0, 5379200.0), "end": (315000.0, 5379000.0), "reason": "unmarked_estuary_delta", "note": "tidal mudflats"}
    ]
    segs, gaps = _apply_route_gaps(ch, gaps_spec)
    assert len(segs) == 1
    assert len(gaps) == 1
    assert gaps[0]["after_segment_id"] == "S01"
    assert gaps[0]["before_segment_id"] == ""


def test_detect_bare_bars_catches_olive_tan_limestone_gravel_island() -> None:
    # Synthetic 100x100 scene at 2 m/px: emerald river with central dry limestone gravel bar (G=18, BR=-26, L=115)
    H, W = 100, 100
    L = np.full((H, W), 50.0, dtype=np.float32)
    G = np.full((H, W), 12.0, dtype=np.float32)
    BR = np.full((H, W), 2.0, dtype=np.float32)
    T = np.full((H, W), 5.0, dtype=np.float32)
    river = np.zeros((H, W), bool)
    river[:, 25:75] = True  # 100 m wide river corridor
    # Central 24x40 px (48x80 m) pale olive-tan gravel island
    L[30:70, 38:62] = 115.0
    G[30:70, 38:62] = 18.0
    BR[30:70, 38:62] = -26.0
    bare = _detect_bare_bars(L, G, BR, T, water_lum=50.0, water_br=2.0, m=2.0, river=river)
    assert bare is not None
    assert bare[50, 50]  # gravel island center detected!
    assert not bare[50, 30]  # west emerald water channel preserved!
    assert not bare[50, 70]  # east emerald water channel preserved!


def test_order_km_markers_handles_multi_river_confluence_reset() -> None:
    # River A (Aigle): km 12 -> 8 -> 4 -> 0 flowing east to confluence at (419880, 5144550)
    # River B (Désert): km 8 -> 4 -> 0 starting right next to confluence and flowing south
    kms = [
        {"km": 12, "pt_utm": [413940, 5141530]},
        {"km": 8, "pt_utm": [415540, 5143990]},
        {"km": 4, "pt_utm": [417460, 5145360]},
        {"km": 0, "pt_utm": [419880, 5144550]},
        {"km": 8, "pt_utm": [420120, 5144480]},
        {"km": 4, "pt_utm": [422850, 5140500]},
        {"km": 0, "pt_utm": [425110, 5137420]},
    ]
    ordered = _order_km_markers(kms, descending=True)
    assert [it[2] for it in ordered] == [12.0, 8.0, 4.0, 0.0, 8.0, 4.0, 0.0]
    assert ordered[3][0] == 419880.0
    assert ordered[4][0] == 420120.0
