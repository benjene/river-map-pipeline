"""Generalized ESRI World Imagery tile fetcher onto any north-up NAD83 UTM grid.

Ported and generalized from MoisieMaps/scripts/satellite.py to support ANY UTM zone
(EPSG:26917..26921 across Quebec, Ontario, New Brunswick, Labrador, Nunavik).
Tiles are cached strictly locally in `data_cache/sat/esri/<z>/<x>/<y>.jpg` and never
committed to Git.
"""
from __future__ import annotations

import io
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from PIL import Image
from pyproj import Transformer

from ..config import get_cache_dir

ESRI_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
DEFAULT_ZOOM = 16

_session_local = threading.local()
_tile_locks: dict[tuple[int, int, int], threading.Lock] = {}
_global_lock = threading.Lock()
_transformers: dict[int, Transformer] = {}


def _get_session() -> requests.Session:
    s = getattr(_session_local, "session", None)
    if s is None:
        s = requests.Session()
        s.headers.update({"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"})
        _session_local.session = s
    return s


def _to_ll(epsg: int) -> Transformer:
    tr = _transformers.get(epsg)
    if tr is None:
        tr = Transformer.from_crs(epsg, 4326, always_xy=True)
        _transformers[epsg] = tr
    return tr


def _ll_to_merc_tile(lon: float, lat: float, z: int) -> tuple[float, float]:
    n = 2 ** z
    x = (lon + 180.0) / 360.0 * n
    lat_r = math.radians(lat)
    y = (1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n
    return x, y


def _fetch_tile(z: int, x: int, y: int) -> np.ndarray:
    cache_dir = get_cache_dir() / "sat" / "esri" / str(z) / str(x)
    path = cache_dir / f"{y}.jpg"
    if path.exists() and path.stat().st_size > 0:
        return np.asarray(Image.open(path).convert("RGB"))

    with _global_lock:
        lk = _tile_locks.setdefault((z, x, y), threading.Lock())
    with lk:
        if path.exists() and path.stat().st_size > 0:
            return np.asarray(Image.open(path).convert("RGB"))
        cache_dir.mkdir(parents=True, exist_ok=True)
        url = ESRI_URL.format(z=z, x=x, y=y)
        last_err = None
        for attempt in range(4):
            try:
                r = _get_session().get(url, timeout=20)
                if r.status_code == 200 and len(r.content) > 200:
                    tmp = path.with_suffix(".tmp")
                    tmp.write_bytes(r.content)
                    tmp.replace(path)
                    return np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"))
            except Exception as exc:
                last_err = exc
            time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"Failed to fetch ESRI tile {z}/{x}/{y}: {last_err}")


class Scene:
    """North-up satellite RGB scene in UTM coordinates (row 0 = north edge y1)."""

    def __init__(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        epsg: int,
        m_per_px: float = 2.0,
        zoom: int = DEFAULT_ZOOM,
        max_workers: int = 8,
    ) -> None:
        self.x0 = float(x0)
        self.y0 = float(y0)
        self.x1 = float(x1)
        self.y1 = float(y1)
        self.epsg = int(epsg)
        self.m_per_px = float(m_per_px)
        self.cols = max(2, int(round((self.x1 - self.x0) / self.m_per_px)))
        self.rows = max(2, int(round((self.y1 - self.y0) / self.m_per_px)))
        self.x1 = self.x0 + self.cols * self.m_per_px
        self.y0 = self.y1 - self.rows * self.m_per_px

        # Sample UTM grid in chunks to convert to Web Mercator tile coordinates
        tr = _to_ll(self.epsg)
        xs = self.x0 + (np.arange(self.cols) + 0.5) * self.m_per_px
        ys = self.y1 - (np.arange(self.rows) + 0.5) * self.m_per_px
        gx, gy = np.meshgrid(xs, ys)
        lons, lats = tr.transform(gx, gy)

        n = 2 ** zoom
        tx_f = (lons + 180.0) / 360.0 * n
        lat_r = np.radians(lats)
        ty_f = (1.0 - np.arcsinh(np.tan(lat_r)) / np.pi) / 2.0 * n

        tx0, tx1 = int(np.floor(tx_f.min())), int(np.floor(tx_f.max()))
        ty0, ty1 = int(np.floor(ty_f.min())), int(np.floor(ty_f.max()))
        tile_coords = [(tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]

        mosaic = np.zeros(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256, 3), dtype=np.uint8)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {(tx, ty): pool.submit(_fetch_tile, zoom, tx, ty) for tx, ty in tile_coords}
            for (tx, ty), fut in futs.items():
                tile_rgb = fut.result()
                r0 = (ty - ty0) * 256
                c0 = (tx - tx0) * 256
                mosaic[r0 : r0 + 256, c0 : c0 + 256] = tile_rgb

        # Bilinear sample from mosaic using OpenCV remap
        import cv2

        map_x = ((tx_f - tx0) * 256.0 - 0.5).astype(np.float32)
        map_y = ((ty_f - ty0) * 256.0 - 0.5).astype(np.float32)
        self.rgb = cv2.remap(mosaic, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def to_px(self, x: float, y: float) -> tuple[float, float]:
        return ((x - self.x0) / self.m_per_px, (self.y1 - y) / self.m_per_px)

    def to_utm(self, col: float, row: float) -> tuple[float, float]:
        return (self.x0 + col * self.m_per_px, self.y1 - row * self.m_per_px)
