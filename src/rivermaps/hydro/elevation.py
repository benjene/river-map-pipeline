"""High-resolution elevation & water-surface drop profile fetcher (NRCan 1 m HRDEM LiDAR + 2 m ArcticDEM).

Uses Cloud-Optimized GeoTIFFs (COGs) discovered via live public STAC APIs:
  1. NRCan HRDEM LiDAR (1 m DTM, covers Quebec south of ~52 N + major corridors across Canada)
     https://datacube.services.geo.ca/stac/api/search  (collection: 'hrdem-lidar')
  2. PGC ArcticDEM v4.1 2 m Mosaic (covers northern Quebec, Nunavik, Ungava, Labrador > 52 N)
     https://stac.pgc.umn.edu/api/v1/search            (collection: 'arcticdem-mosaics-v4.1-2m')

Reads only the tiny HTTP byte-ranges covering the requested channel/rapid coordinates
via rasterio/GDAL `/vsicurl/`, avoiding multi-gigabyte tile downloads.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import rasterio
import requests
from pyproj import Transformer
from shapely.geometry import LineString

NRCAN_STAC_SEARCH = "https://datacube.services.geo.ca/stac/api/search"
ARCTICDEM_STAC_SEARCH = "https://stac.pgc.umn.edu/api/v1/search"


def find_dem_cogs(bbox_lonlat: tuple[float, float, float, float]) -> tuple[str, list[str]]:
    """Find best available high-res DEM COG URLs intersecting bbox_lonlat (min_lon, min_lat, max_lon, max_lat).
    Returns (source_name, list_of_cog_urls). Prefers 1 m HRDEM LiDAR DTM, falls back to 2 m ArcticDEM.
    """
    # 1. Try NRCan HRDEM 1 m LiDAR DTM
    try:
        r = requests.post(
            NRCAN_STAC_SEARCH,
            json={"collections": ["hrdem-lidar"], "bbox": list(bbox_lonlat), "limit": 20},
            timeout=15,
        )
        if r.ok:
            feats = r.json().get("features", [])
            urls = []
            for ft in feats:
                assets = ft.get("assets", {})
                # Prefer DTM (bare earth / water surface) over DSM (treetops)
                for key in ("dtm", "dtm-1m", "elevation", "data"):
                    if key in assets and assets[key].get("href", "").lower().endswith((".tif", ".tiff")):
                        urls.append(assets[key]["href"])
                        break
                else:
                    for k, v in assets.items():
                        href = v.get("href", "")
                        if "dtm" in k.lower() and href.lower().endswith((".tif", ".tiff")):
                            urls.append(href)
                            break
            if urls:
                return "hrdem_lidar_1m", urls
    except Exception:
        pass

    # 2. Fallback: PGC ArcticDEM 2 m mosaic (covers northern QC / Nunavik / Labrador)
    try:
        r = requests.post(
            ARCTICDEM_STAC_SEARCH,
            json={"collections": ["arcticdem-mosaics-v4.1-2m"], "bbox": list(bbox_lonlat), "limit": 10},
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
                return "arcticdem_2m", urls
    except Exception:
        pass

    return "none", []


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
