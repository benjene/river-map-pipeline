"""Affine transform utilities, UTM/NAD27 helpers, and Canadian NTS sheet geometry."""
from __future__ import annotations

import math
import re
from typing import Iterable

import numpy as np
from pyproj import Transformer

# Standard 1:250,000 letter layout within a 4° x 8° NTS series block (south-to-north rows, west-to-east cols)
_NTS_LETTERS = ["DCBA", "EFGH", "LKJI", "MNOP"]
# Standard 1:50,000 4x4 layout within a 1° x 2° letter block (south-to-north rows, west-to-east cols)
_NTS_16 = [
    [4, 3, 2, 1],
    [5, 6, 7, 8],
    [12, 11, 10, 9],
    [13, 14, 15, 16],
]
_NTS_PARSE_RE = re.compile(r"^\s*(\d{2})\s*([A-Pa-p])\s*[/\-]?\s*(\d{1,2})?\s*$")


def aff_apply(aff: Iterable[float], x: float, y: float) -> tuple[float, float]:
    """Apply 6-param affine [a, b, c, d, e, f]: X = a*x + c*y + e, Y = b*x + d*y + f."""
    a, b, c, d, e, f = aff
    return (a * x + c * y + e, b * x + d * y + f)


def aff_invert(aff: Iterable[float]) -> list[float]:
    a, b, c, d, e, f = aff
    det = a * d - b * c
    if abs(det) < 1e-15:
        raise ValueError("Singular affine transform")
    ia, ib, ic, id_ = d / det, -b / det, -c / det, a / det
    ie = -(ia * e + ic * f)
    if_ = -(ib * e + id_ * f)
    return [float(ia), float(ib), float(ic), float(id_), float(ie), float(if_)]


def aff_compose(m2: Iterable[float], m1: Iterable[float]) -> list[float]:
    """Return m2(m1(x, y))."""
    a2, b2, c2, d2, e2, f2 = m2
    a1, b1, c1, d1, e1, f1 = m1
    return [
        float(a2 * a1 + c2 * b1),
        float(b2 * a1 + d2 * b1),
        float(a2 * c1 + c2 * d1),
        float(b2 * c1 + d2 * d1),
        float(a2 * e1 + c2 * f1 + e2),
        float(b2 * e1 + d2 * f1 + f2),
    ]


def fit_affine_lsq(src_pts: np.ndarray, dst_pts: np.ndarray) -> tuple[list[float], np.ndarray]:
    """Least-squares 6-parameter affine mapping src_pts (N,2) -> dst_pts (N,2). Returns (aff, residuals)."""
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    A = np.column_stack([src, np.ones(len(src))])
    (a, c, e), _, _, _ = np.linalg.lstsq(A, dst[:, 0], rcond=None)
    (b, d, f), _, _, _ = np.linalg.lstsq(A, dst[:, 1], rcond=None)
    pred = np.column_stack([a * src[:, 0] + c * src[:, 1] + e, b * src[:, 0] + d * src[:, 1] + f])
    res = np.hypot(pred[:, 0] - dst[:, 0], pred[:, 1] - dst[:, 1])
    return [float(a), float(b), float(c), float(d), float(e), float(f)], res


def utm_zone_for_lon(lon: float) -> int:
    return int(math.floor((lon + 180.0) / 6.0)) + 1


def epsg_for_utm(zone: int, datum: str = "NAD83") -> int:
    d = datum.upper().replace(" ", "")
    if d in ("NAD83", "WGS84", "WGS1984"):
        return 26900 + int(zone)
    if d == "NAD27":
        return 26700 + int(zone)
    raise ValueError(f"Unsupported datum: {datum}")


def nad27_to_nad83_utm(e: float, n: float, zone: int) -> tuple[float, float]:
    """Convert NAD27 UTM coordinates to NAD83 UTM using NTv2 grid (ca_nrc_ntv2_0.tif)."""
    tr = Transformer.from_crs(f"EPSG:{26700 + zone}", f"EPSG:{26900 + zone}", always_xy=True)
    x, y = tr.transform(e, n)
    return float(x), float(y)


def lonlat_to_nts(lon: float, lat: float) -> str:
    """Return Canadian NTS 1:50,000 sheet code (south of 68 N), e.g. '23B14'."""
    series = int((-lon - 48.0) // 8.0) * 10 + int((lat - 40.0) // 4.0)
    lon0 = -(48.0 + 8.0 * (series // 10)) - 8.0
    lat0 = 40.0 + 4.0 * (series % 10)
    col = int((lon - lon0) // 2.0)
    row = int((lat - lat0) // 1.0)
    letter = _NTS_LETTERS[row][col]
    c16 = int(((lon - lon0) - 2.0 * col) // 0.5)
    r16 = int(((lat - lat0) - row) // 0.25)
    return f"{series}{letter}{_NTS_16[r16][c16]:02d}"


def nts_to_bbox(code: str) -> tuple[float, float, float, float]:
    """Convert Canadian NTS 1:50,000 (e.g. '22B/02', '23B15') or 1:250,000 ('22B') code
    to (min_lon, min_lat, max_lon, max_lat) in WGS84 degrees (south of 68 N).
    """
    m = _NTS_PARSE_RE.match(code)
    if not m:
        raise ValueError(f"Unrecognized NTS sheet code: {code!r}")
    series = int(m.group(1))
    letter = m.group(2).upper()
    sheet_s = m.group(3)

    lon0 = -(48.0 + 8.0 * (series // 10)) - 8.0
    lat0 = 40.0 + 4.0 * (series % 10)

    l_row = l_col = None
    for r_idx, row_str in enumerate(_NTS_LETTERS):
        if letter in row_str:
            l_row = r_idx
            l_col = row_str.index(letter)
            break
    if l_row is None or l_col is None:
        raise ValueError(f"Invalid NTS letter: {letter!r}")

    min_lon = lon0 + 2.0 * l_col
    min_lat = lat0 + 1.0 * l_row
    if not sheet_s:
        return (min_lon, min_lat, min_lon + 2.0, min_lat + 1.0)

    sheet = int(sheet_s)
    if not (1 <= sheet <= 16):
        raise ValueError(f"Invalid NTS 1:50k sheet number: {sheet}")
    for r16, row_nums in enumerate(_NTS_16):
        if sheet in row_nums:
            c16 = row_nums.index(sheet)
            s_lon = min_lon + 0.5 * c16
            s_lat = min_lat + 0.25 * r16
            return (s_lon, s_lat, s_lon + 0.5, s_lat + 0.25)
    raise ValueError(f"Could not map NTS code: {code!r}")
