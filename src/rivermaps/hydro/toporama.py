"""Federal Toporama WMS hydrography & GeoNames toponymy fetchers (Canada-wide)."""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import requests
from PIL import Image

from ..config import get_cache_dir

TOPORAMA_WMS = "https://maps.geogratis.gc.ca/wms/toporama_en"
GEONAMES_API = "https://geogratis.gc.ca/services/geoname/en/geonames.json"


def fetch_toporama_layer(
    bbox_utm: tuple[float, float, float, float],
    epsg: int,
    m_per_px: float = 16.0,
    layers: str = "hydrography",
) -> tuple[np.ndarray, tuple[float, float, float, float], float]:
    """Fetch a clean Toporama WMS layer in UTM coordinates (cached locally).

    Returns (rgb_array (H, W, 3), exact_bbox_utm (x0, y0, x1, y1), exact_m_per_px).
    Grid-snaps bbox to integer multiples of m_per_px so pixel-to-UTM math is exact.
    """
    x0, y0, x1, y1 = bbox_utm
    x0 = float(np.floor(x0 / m_per_px) * m_per_px)
    y0 = float(np.floor(y0 / m_per_px) * m_per_px)
    x1 = float(np.ceil(x1 / m_per_px) * m_per_px)
    y1 = float(np.ceil(y1 / m_per_px) * m_per_px)
    w = int(round((x1 - x0) / m_per_px))
    h = int(round((y1 - y0) / m_per_px))
    max_tile = 2048
    if w > max_tile or h > max_tile:
        out = np.full((h, w, 3), 255, dtype=np.uint8)
        for ty in range(0, h, max_tile):
            th = min(max_tile, h - ty)
            sub_y1 = y1 - ty * m_per_px
            sub_y0 = sub_y1 - th * m_per_px
            for tx in range(0, w, max_tile):
                tw = min(max_tile, w - tx)
                sub_x0 = x0 + tx * m_per_px
                sub_x1 = sub_x0 + tw * m_per_px
                tile_rgb, _, _ = fetch_toporama_layer((sub_x0, sub_y0, sub_x1, sub_y1), epsg, m_per_px=m_per_px, layers=layers)
                out[ty : ty + th, tx : tx + tw] = tile_rgb[:th, :tw]
        return out, (x0, y0, x1, y1), m_per_px

    cache_dir = get_cache_dir() / "hydro" / "toporama"
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(f"{layers}|{epsg}|{x0:.1f}|{y0:.1f}|{x1:.1f}|{y1:.1f}|{w}x{h}".encode()).hexdigest()[:16]
    cache_path = cache_dir / f"{layers}_{epsg}_{key}.png"

    if not cache_path.exists():
        params = {
            "SERVICE": "WMS",
            "VERSION": "1.1.1",
            "REQUEST": "GetMap",
            "LAYERS": layers,
            "STYLES": "",
            "SRS": f"EPSG:{epsg}",
            "BBOX": f"{x0:.3f},{y0:.3f},{x1:.3f},{y1:.3f}",
            "WIDTH": str(w),
            "HEIGHT": str(h),
            "FORMAT": "image/png",
            "BGCOLOR": "0xFFFFFF",
        }
        r = requests.get(TOPORAMA_WMS, params=params, timeout=45)
        r.raise_for_status()
        if "image/png" not in r.headers.get("Content-Type", ""):
            raise RuntimeError(f"Toporama WMS returned non-PNG: {r.text[:300]}")
        cache_path.write_bytes(r.content)

    rgb = np.asarray(Image.open(cache_path).convert("RGB"))
    return rgb, (x0, y0, x1, y1), m_per_px


def toporama_water_mask(rgb: np.ndarray) -> np.ndarray:
    """Binary water mask (float32 0/1) from Toporama `hydrography` WMS layer (white bg)."""
    f = rgb.astype(np.float32)
    # Any non-white pixel in the hydrography-only layer is river/lake/shoreline water!
    non_white = (255.0 - f.min(axis=2)) > 18.0
    return non_white.astype(np.float32)


def lookup_geoname(query: str, province: str = "24") -> list[dict]:
    """Query Canadian GeoNames (CGNDB). province='24' is Quebec (pass '' for all Canada)."""
    params = {"q": query}
    if province:
        params["province"] = province
    r = requests.get(GEONAMES_API, params=params, timeout=15)
    r.raise_for_status()
    return r.json().get("items", [])
