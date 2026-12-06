"""High-resolution elevation & water-surface drop profile fetcher (NRCan 1 m HRDEM + 2 m ArcticDEM + 30 m MRDEM).

Uses Cloud-Optimized GeoTIFFs (COGs) discovered via live public STAC APIs:
  1. NRCan HRDEM 1 m Mosaic & LiDAR DTM (covers Quebec south of ~52 N + major corridors across Canada)
     https://datacube.services.geo.ca/stac/api/search  (collections: 'hrdem-mosaic-1m', 'hrdem-lidar')
  2. PGC ArcticDEM v4.1 2 m Mosaic (covers northern Quebec, Nunavik, Ungava, Labrador > ~55 N)
     https://stac.pgc.umn.edu/api/v1/search            (collection: 'arcticdem-mosaics-v4.1-2m')
  3. NRCan MRDEM 30 m DTM (seamless HRDEM + Copernicus GLO-30 mosaic covering 100% of Canada,
     including the ~52-55 N latitude belt between LiDAR and ArcticDEM)
     https://datacube.services.geo.ca/stac/api/search  (collection: 'mrdem-30')

Reads only the tiny HTTP byte-ranges covering the requested channel/rapid coordinates
via rasterio/GDAL `/vsicurl/`, avoiding multi-gigabyte tile downloads.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject
import requests
from pyproj import Transformer
from shapely.geometry import LineString

from ..config import get_cache_dir

NRCAN_STAC_SEARCH = "https://datacube.services.geo.ca/stac/api/search"
ARCTICDEM_STAC_SEARCH = "https://stac.pgc.umn.edu/api/v1/search"
_COG_CACHE: dict[tuple[float, float, float, float], tuple[str, list[str]]] = {}


def find_dem_cogs(bbox_lonlat: tuple[float, float, float, float]) -> tuple[str, list[str]]:
    """Find best available high-res DEM COG URLs intersecting bbox_lonlat (min_lon, min_lat, max_lon, max_lat).
    Returns (source_name, list_of_cog_urls). Prefers 1 m HRDEM LiDAR DTM, falls back to 2 m ArcticDEM.
    Caches lookups per 0.1-degree tile bucket so a 130-rapid river only queries STAC ~3-5 times instead of 130!
    """
    key = (
        round(bbox_lonlat[0] * 10.0) / 10.0 - 0.1,
        round(bbox_lonlat[1] * 10.0) / 10.0 - 0.1,
        round(bbox_lonlat[2] * 10.0) / 10.0 + 0.1,
        round(bbox_lonlat[3] * 10.0) / 10.0 + 0.1,
    )
    if key in _COG_CACHE:
        return _COG_CACHE[key]
    q_bbox = list(key)
    def _nrcan_dtm_urls(collection: str, limit: int = 12) -> list[str]:
        try:
            r = requests.post(
                NRCAN_STAC_SEARCH,
                json={"collections": [collection], "bbox": q_bbox, "limit": limit},
                timeout=15,
            )
            if not r.ok:
                return []
            urls: list[str] = []
            for ft in r.json().get("features", []):
                assets = ft.get("assets", {})
                for k_name in ("dtm", "dtm-1m", "elevation", "dem", "data"):
                    if k_name in assets and assets[k_name].get("href", "").lower().endswith((".tif", ".tiff")):
                        urls.append(assets[k_name]["href"])
                        break
                else:
                    for k, v in assets.items():
                        href = v.get("href", "")
                        if "dtm" in k.lower() and href.lower().endswith((".tif", ".tiff")):
                            urls.append(href)
                            break
            return urls
        except Exception:
            return []

    # 1a. Try NRCan HRDEM 1 m Mosaic DTM (fast single-COG seamless mosaic), then 1b individual LiDAR projects
    for col, tag in (("hrdem-mosaic-1m", "hrdem_lidar_1m"), ("hrdem-lidar", "hrdem_lidar_1m")):
        urls = _nrcan_dtm_urls(col, limit=15)
        if urls:
            _COG_CACHE[key] = (tag, urls)
            return _COG_CACHE[key]

    # 2. Fallback: PGC ArcticDEM 2 m mosaic (covers northern QC / Nunavik / Labrador)
    try:
        r = requests.post(
            ARCTICDEM_STAC_SEARCH,
            json={"collections": ["arcticdem-mosaics-v4.1-2m"], "bbox": q_bbox, "limit": 10},
            timeout=15,
        )
        if r.ok:
            feats = r.json().get("features", [])
            urls = []
            for ft in feats:
                assets = ft.get("assets", {})
                if "dem" in assets and assets["dem"].get("href"):
                    urls.append(assets["dem"]["href"])
            if urls:
                _COG_CACHE[key] = ("arcticdem_2m", urls)
                return _COG_CACHE[key]
    except Exception:
        pass

    # 3. Canada-wide fallback: NRCan MRDEM 30 m DTM (HRDEM + Copernicus GLO-30; bridges 52-55 N belt)
    urls = _nrcan_dtm_urls("mrdem-30", limit=5)
    if urls:
        _COG_CACHE[key] = ("mrdem_30m", urls)
        return _COG_CACHE[key]

    _COG_CACHE[key] = ("none", [])
    return _COG_CACHE[key]


def sample_channel_elevation_profile(
    line_utm: LineString,
    epsg_utm: int,
    step_m: float = 5.0,
) -> dict[str, Any]:
    """Sample high-res elevation every `step_m` along a UTM LineString (upstream -> downstream).

    Returns dict with `source`, `distances_m`, `elevations_m`, `total_drop_m`,
    `mean_slope_m_km`, `max_local_slope_m_km`, and `valid_frac`.
    """
    length = line_utm.length
    if length < step_m:
        dists = np.array([0.0, length], dtype=np.float64)
    else:
        n = int(np.ceil(length / step_m)) + 1
        dists = np.linspace(0.0, length, n)

    pts_utm = np.array([[line_utm.interpolate(d).x, line_utm.interpolate(d).y] for d in dists])
    tr_to_ll = Transformer.from_crs(epsg_utm, 4326, always_xy=True)
    lons, lats = tr_to_ll.transform(pts_utm[:, 0], pts_utm[:, 1])
    bbox_ll = (float(lons.min() - 0.002), float(lats.min() - 0.002), float(lons.max() + 0.002), float(lats.max() + 0.002))

    source, cog_urls = find_dem_cogs(bbox_ll)
    elev = np.full(len(dists), np.nan, dtype=np.float64)

    if cog_urls:
        env_opts = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.tiff"}
        with rasterio.Env(**env_opts):
            for url in cog_urls:
                missing = np.isnan(elev)
                if not missing.any():
                    break
                try:
                    with rasterio.open(url) as ds:
                        tr_to_ds = Transformer.from_crs(epsg_utm, ds.crs, always_xy=True)
                        xs, ys = tr_to_ds.transform(pts_utm[missing, 0], pts_utm[missing, 1])
                        b = ds.bounds
                        in_b = (xs >= b.left) & (xs <= b.right) & (ys >= b.bottom) & (ys <= b.top)
                        if not in_b.any():
                            continue
                        idxs = np.where(missing)[0][in_b]
                        coords = list(zip(xs[in_b], ys[in_b]))
                        vals = np.array([v[0] for v in ds.sample(coords)], dtype=np.float64)
                        nodata = ds.nodata
                        if nodata is not None:
                            vals[np.isclose(vals, nodata)] = np.nan
                        vals[(vals < -100.0) | (vals > 3000.0)] = np.nan
                        elev[idxs] = vals
                except Exception:
                    continue

    valid = ~np.isnan(elev)
    valid_frac = float(valid.mean())
    if valid.sum() < 2:
        return {
            "source": source,
            "n_stations": len(dists),
            "valid_frac": round(valid_frac, 3),
            "total_drop_m": None,
            "mean_slope_m_km": None,
            "max_local_slope_m_km": None,
            "distances_m": dists.tolist(),
            "elevations_m": [None if np.isnan(v) else round(float(v), 2) for v in elev],
        }

    # Interpolate tiny gaps for smooth slope calculation
    elev_interp = np.interp(dists, dists[valid], elev[valid])
    # Compute robust 25 m rolling slope (m/km, positive = drop downstream)
    win = max(1, int(round(25.0 / step_m)))
    if len(elev_interp) > win:
        local_drop = elev_interp[:-win] - elev_interp[win:]
        local_dist = dists[win:] - dists[:-win]
        local_slope_m_km = (local_drop / np.maximum(1.0, local_dist)) * 1000.0
        max_slope = float(np.max(local_slope_m_km))
    else:
        max_slope = float((elev_interp[0] - elev_interp[-1]) / max(1.0, length) * 1000.0)

    total_drop = float(elev_interp[0] - elev_interp[-1])
    mean_slope = total_drop / max(1.0, length) * 1000.0
    return {
        "source": source,
        "n_stations": len(dists),
        "valid_frac": round(valid_frac, 3),
        "total_drop_m": round(total_drop, 2),
        "mean_slope_m_km": round(mean_slope, 2),
        "max_local_slope_m_km": round(max_slope, 2),
        "distances_m": [round(float(d), 1) for d in dists],
        "elevations_m": [None if np.isnan(v) else round(float(v), 2) for v in elev],
    }


def fetch_dem_window(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    epsg_utm: int,
    out_h: int,
    out_w: int,
    fetch_m_per_px: float = 4.0,
) -> tuple[np.ndarray | None, str]:
    """Fetch a high-res bare-earth DEM grid (1 m HRDEM LiDAR or 2 m ArcticDEM only)
    for a UTM bounding box, cached locally in `data_cache/dem/`.

    Returns `(dem_float32_array_or_None, source_name)`. Skips coarse 30 m MRDEM because
    30 m pixels cannot resolve narrow riverbanks for channel-tracing HAND masks.
    """
    tr_to_ll = Transformer.from_crs(epsg_utm, 4326, always_xy=True)
    lons, lats = tr_to_ll.transform([x0, x1], [y0, y1])
    bbox_ll = (float(min(lons)), float(min(lats)), float(max(lons)), float(max(lats)))
    source, cog_urls = find_dem_cogs(bbox_ll)
    if source not in ("hrdem_lidar_1m", "arcticdem_2m") or not cog_urls:
        return None, source

    # Fetch at 4 m/px (4x faster over HTTP /vsicurl/) and resize cleanly to (out_h, out_w)
    fh = max(16, min(out_h, int(round((y1 - y0) / fetch_m_per_px))))
    fw = max(16, min(out_w, int(round((x1 - x0) / fetch_m_per_px))))
    cache_dir = get_cache_dir() / "dem" / f"epsg{epsg_utm}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(f"{source}:{x0:.1f}:{y0:.1f}:{x1:.1f}:{y1:.1f}:{fw}x{fh}".encode()).hexdigest()[:16]
    cache_file = cache_dir / f"{source}_{key}.npy"

    if cache_file.exists():
        dem_small = np.load(cache_file)
    else:
        dem_small = np.full((fh, fw), np.nan, dtype=np.float32)
        dst_tr = from_bounds(x0, y0, x1, y1, fw, fh)
        env_opts = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.tiff"}
        with rasterio.Env(**env_opts):
            for url in cog_urls[:4]:
                if float((~np.isnan(dem_small)).mean()) > 0.98:
                    break
                try:
                    with rasterio.open(url) as ds:
                        tmp = np.full((fh, fw), np.nan, dtype=np.float32)
                        reproject(
                            source=rasterio.band(ds, 1),
                            destination=tmp,
                            src_transform=ds.transform,
                            src_crs=ds.crs,
                            src_nodata=ds.nodata,
                            dst_transform=dst_tr,
                            dst_crs=f"EPSG:{epsg_utm}",
                            dst_nodata=np.nan,
                            resampling=Resampling.bilinear,
                        )
                        valid_tmp = ~np.isnan(tmp) & (tmp > -100.0) & (tmp < 3000.0)
                        fill_mask = np.isnan(dem_small) & valid_tmp
                        dem_small[fill_mask] = tmp[fill_mask]
                except Exception:
                    continue
        if float((~np.isnan(dem_small)).mean()) < 0.25:
            return None, "none"
        np.save(cache_file, dem_small)

    if dem_small.shape != (out_h, out_w):
        # NaN-safe linear upsampling
        valid = (~np.isnan(dem_small)).astype(np.float32)
        vals = np.where(np.isnan(dem_small), 0.0, dem_small).astype(np.float32)
        v_up = cv2.resize(vals, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        w_up = cv2.resize(valid, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        dem = np.where(w_up > 0.25, v_up / np.maximum(w_up, 1e-6), np.nan).astype(np.float32)
    else:
        dem = dem_small
    return dem, source
