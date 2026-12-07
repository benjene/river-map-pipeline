"""Generalized satellite water, whitewater, sandbar, and mid-channel Dijkstra engine.

Ported and generalized from MoisieMaps/scripts/satwater.py to work in ANY UTM zone
(EPSG:26917..26921) and with ANY map family (including B&W photocopies!), using
Toporama `LAYERS=hydrography` (optionally fused with guide sheet water) as the
coarse hydrography prior.
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from shapely.geometry import LineString

from ..hydro.imagery import Scene
from ..hydro.toporama import fetch_toporama_layer, toporama_water_mask

M_PER_PX = 2.0
LAND_COST = 160.0
UNCLEAR_COST = 45.0
WHITE_DISCOUNT = 0.75
BLACK_SHARE = 0.33
DEEP_M = 60.0
BARE_MAX_SHARE = 0.45
SEARCH_BAND_M = 60.0


def _hist_index(L: np.ndarray, G: np.ndarray, BR: np.ndarray, T: np.ndarray) -> np.ndarray:
    i = np.clip(L // 16, 0, 15).astype(np.int32)
    j = np.clip((G + 24) // 8, 0, 7).astype(np.int32)
    k = np.clip((BR + 42) // 9, 0, 7).astype(np.int32)
    t = np.digitize(T, [3.0, 7.0, 14.0]).astype(np.int32)
    return ((i * 8 + j) * 8 + k) * 4 + t


def _hist(idx: np.ndarray, sel: np.ndarray) -> np.ndarray:
    h = np.bincount(idx[sel], minlength=4096).astype(np.float64).reshape(16, 8, 8, 4)
    h = ndimage.gaussian_filter(h, sigma=(0.8, 0.8, 0.8, 0.5), mode="nearest")
    return (h / max(float(h.sum()), 1.0)).ravel()


def _detect_bare_bars(
    L: np.ndarray,
    G: np.ndarray,
    BR: np.ndarray,
    T: np.ndarray,
    water_lum: float,
    water_br: float,
    m: float,
    river: np.ndarray | None = None,
) -> np.ndarray | None:
    """Detect warm dry sand/cobble/gravel bars inside the river band (rejects limestone point bars!)."""
    bare = (
        (
            ((BR <= water_br - 8.0) & (G <= 15.0))
            | ((BR <= min(-14.0, water_br - 10.0)) & (G <= 26.0) & (L >= max(water_lum + 22.0, 92.0)))
        )
        & (T <= 15.0)
        & (L >= max(water_lum + 14.0, (water_lum + 125.0) / 2.0))
    )
    bare = ndimage.binary_opening(bare, iterations=1)
    lab, n = ndimage.label(bare)
    if n:
        sizes = ndimage.sum(bare, lab, index=np.arange(1, n + 1))
        keep = np.zeros(n + 1, bool)
        keep[1:] = sizes >= 200.0 / (m * m)
        bare = keep[lab]
        k = max(1, int(14.0 / m))
        closed = ndimage.binary_closing(np.pad(bare, k), iterations=k)[k:-k, k:-k]
        bare = bare | (closed & (L >= water_lum + 10.0) & (BR <= -4.0))

    if river is not None and river.any():
        if float(bare[river].mean()) > BARE_MAX_SHARE:
            return None

        def pieces(mask: np.ndarray) -> int:
            lb, cnt = ndimage.label(mask)
            if not cnt:
                return 0
            sz = ndimage.sum(mask, lb, index=np.arange(1, cnt + 1))
            return int((sz >= 2000.0 / (m * m)).sum())

        whole = pieces(river)
        lab, n = ndimage.label(bare)
        for i in range(1, n + 1):
            comp = lab == i
            if not (comp & river).any():
                continue
            if pieces(river & ~ndimage.binary_dilation(comp, iterations=2)) > whole:
                bare = bare & ~comp
    return bare


class SatWater:
    """Local satellite + hydrography water classifier and mid-channel Dijkstra pathfinder."""

    def __init__(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        epsg: int,
        map_water_fn=None,
        m_per_px: float = M_PER_PX,
        force_map: bool = False,
    ) -> None:
        self.epsg = int(epsg)
        self.scene = Scene(x0, y0, x1, y1, epsg=self.epsg, m_per_px=m_per_px)
        self.m = self.scene.m_per_px
        self.w = self.scene.cols
        self.h = self.scene.rows

        if map_water_fn is not None:
            self.map_water = map_water_fn(self.scene.x0, self.scene.y0, self.scene.x1, self.scene.y1, self.h, self.w)
        else:
            ref_rgb, _, _ = fetch_toporama_layer(
                (self.scene.x0, self.scene.y0, self.scene.x1, self.scene.y1),
                epsg=self.epsg,
                m_per_px=max(6.0, self.m * 3.0),
                layers="hydrography",
            )
            mw = toporama_water_mask(ref_rgb)
            self.map_water = cv2.resize(mw, (self.w, self.h), interpolation=cv2.INTER_NEAREST) > 0.3

        self.quality: dict[str, Any] = {}
        self.white = np.zeros((self.h, self.w), bool)
        self.rough = np.zeros((self.h, self.w), bool)
        self.sees_white = False
        self.sure_land = np.zeros((self.h, self.w), bool)
        self.bare = np.zeros((self.h, self.w), bool)
        self.fill = np.zeros((self.h, self.w), bool)
        self.allow_black = True

        water = None
        if self.map_water.any() and not force_map:
            water = self._classify()
            din = ndimage.distance_transform_edt(self.map_water) * self.m
            wide = 2.0 * float(np.percentile(din[self.map_water], 90)) >= 100.0
            if water is not None and wide and self.quality.get("water_share_of_map_band", 1.0) < 0.5:
                if self.quality.get("black_water"):
                    self.allow_black = False
                    self.white[:] = False
                    self.rough[:] = False
                    water = self._classify()
            if water is not None and wide and self.quality.get("separation", 1.0) < 0.75:
                self.quality["why_map"] = "poor land/water separation on wide river"
                self.white[:] = False
                self.rough[:] = False
                self.sees_white = False
                water = None

        if water is None:
            self.source = "map"
            self.water = self.map_water & ~self._bare_on_map()
        else:
            self.source = "satellite"
            maybe = self.map_water & ~self.sure_land & ~self.bare
            far = maybe & (ndimage.distance_transform_edt(~water) * self.m > 40.0)
            if far.any():
                grow = ndimage.binary_dilation(far, iterations=max(1, int(45.0 / self.m)), mask=maybe)
                self.fill = grow & ~water
                water = water | self.fill
            self.water = water
        self._finish()

    def to_px(self, x: float, y: float) -> tuple[float, float]:
        return self.scene.to_px(x, y)

    def to_utm(self, col: float, row: float) -> tuple[float, float]:
        return self.scene.to_utm(col, row)

    def _bare_on_map(self) -> np.ndarray:
        if not self.map_water.any():
            return np.zeros((self.h, self.w), bool)
        rgb = self.scene.rgb.astype(np.float32)
        sm = ndimage.uniform_filter(rgb, size=(3, 3, 1))
        L = sm.mean(axis=2)
        G = sm[..., 1] - (sm[..., 0] + sm[..., 2]) / 2.0
        BR = sm[..., 2] - sm[..., 0]
        raw_l = rgb.mean(axis=2)
        mean = ndimage.uniform_filter(raw_l, 5)
        T = np.sqrt(np.maximum(ndimage.uniform_filter(raw_l * raw_l, 5) - mean * mean, 0.0))
        core = self.map_water & (L <= float(np.percentile(L[self.map_water], 60)))
        bare = _detect_bare_bars(
            L, G, BR, T, float(np.percentile(L[core], 50)), float(np.percentile(BR[core], 50)), self.m, river=self.map_water
        )
        if bare is None:
            bare = np.zeros((self.h, self.w), bool)
        self.bare = bare
        return bare & self.map_water

    def _classify(self) -> np.ndarray | None:
        m = self.m
        rgb = self.scene.rgb.astype(np.float32)
        sm = ndimage.uniform_filter(rgb, size=(3, 3, 1))
        L = sm.mean(axis=2)
        G = sm[..., 1] - (sm[..., 0] + sm[..., 2]) / 2.0
        BR = sm[..., 2] - sm[..., 0]
        raw_l = rgb.mean(axis=2)
        mean = ndimage.uniform_filter(raw_l, 5)
        T = np.sqrt(np.maximum(ndimage.uniform_filter(raw_l * raw_l, 5) - mean * mean, 0.0))
        idx = _hist_index(L, G, BR, T)
        din = ndimage.distance_transform_edt(self.map_water) * m
        dout = ndimage.distance_transform_edt(~self.map_water) * m
        prior = np.clip((din - dout) / 12.0, -3.0, 0.0)

        seed_l = dout >= 25.0
        if seed_l.sum() < 4000:
            self.quality["why_map"] = "too little land in window"
            return None
        hl = _hist(idx, seed_l)
        unlike = ndimage.uniform_filter(np.log(hl[idx] + 1e-7), 5)
        land_l80 = float(np.percentile(L[seed_l], 80))
        # Dry pale tan/limestone gravel & sand bars stick out strongly from dark boreal forest,
        # so NEVER allow warm bright dry bars (L high & R >> B) to hijack the initial water seed!
        not_dry_bar = ~((L >= max(85.0, land_l80 + 18.0)) & (BR <= -10.0))
        cand = (dout <= 35.0) & (unlike < np.percentile(unlike[seed_l], 3.5)) & not_dry_bar
        cand = ndimage.binary_opening(cand, iterations=1)
        lab, n = ndimage.label(cand)
        if n:
            sizes = ndimage.sum(cand, lab, index=np.arange(1, n + 1))
            keep = np.zeros(n + 1, bool)
            keep[1:] = sizes >= 300.0 / (m * m)
            cand = keep[lab]
        seed_w = ndimage.binary_erosion(cand, iterations=1)
        if seed_w.sum() < 500:
            # Fallback for emerald/clear rivers whose hue is close to forest: seed from coolest/darkest
            # non-bar pixels strictly inside the mapped water corridor!
            mw_cool = self.map_water & not_dry_bar
            if mw_cool.sum() >= 600:
                l_hi = float(np.percentile(L[mw_cool], 55))
                br_lo = float(np.percentile(BR[mw_cool], 35))
                cand = mw_cool & (L <= l_hi) & (BR >= br_lo)
                cand = ndimage.binary_opening(cand, iterations=1)
                seed_w = ndimage.binary_erosion(cand, iterations=1)
        if seed_w.sum() < 500:
            self.quality["why_map"] = "no water standing out from land"
            return None

        black = False
        lc = float(np.percentile(L[cand], 20))
        if lc < 30.0:
            darkest = cand & (L <= lc + 12.0)
            core = darkest & (G <= float(np.percentile(G[darkest], 50)) + 6.0)
            core = ndimage.binary_opening(core, iterations=1)
            if self.allow_black and core.sum() >= 500 and core.sum() >= BLACK_SHARE * cand.sum():
                seed_w, black = core, True
        self.quality["black_water"] = black

        seed_l = ~ndimage.binary_dilation(cand, iterations=3)
        water_g_seed = float(np.percentile(G[seed_w], 65))
        water, llr, typical = None, None, np.zeros((self.h, self.w), bool)
        for _ in range(2):
            hw, hl = _hist(idx, seed_w), _hist(idx, seed_l)
            llr = np.clip(np.log((hw[idx] + 1e-6) / (hl[idx] + 1e-6)), -6.0, 6.0)
            water = ndimage.uniform_filter(llr + prior, 5) > 0.0
            like_land = ndimage.uniform_filter(np.log(hl[idx] + 1e-7), 5)
            typical = like_land >= np.percentile(like_land[seed_l], 8.0)
            if black:
                around = ndimage.uniform_filter(water.astype(np.float32), 9)
                water = water | ((around >= 0.45) & (dout <= 45.0) & ~typical & (G <= water_g_seed + 4.0))
            # Reject dark-green conifer canopy outside the mapped water channel
            spruce_canopy = (dout >= 12.0) & (G >= max(5.0, water_g_seed + 4.5)) & (L <= 85.0)
            water = water & ~spruce_canopy
            core = ndimage.binary_erosion(water, iterations=2) & (dout <= 80.0)
            far = ~ndimage.binary_dilation(water, iterations=5)
            if core.sum() < 500 or far.sum() < 4000:
                break
            seed_w, seed_l = core, far
            water_g_seed = float(np.percentile(G[seed_w], 65))

        assert water is not None and llr is not None
        sep = float(np.mean(llr[seed_w] > 2.0)) if seed_w.any() else 0.0
        self.sure_land = typical & ~water
        dark = float(np.percentile(L[seed_w], 50))
        water_br = float(np.percentile(BR[seed_w], 50))

        bare = _detect_bare_bars(L, G, BR, T, dark, water_br, m, river=(water | self.map_water))
        if bare is None:
            self.quality["why_map"] = "pale image: river looks like sand"
            self.bare = np.zeros_like(water)
            return None
        self.bare = bare
        water = water & ~self.bare
        self.quality.update({"separation": round(sep, 2), "water_lum": round(dark, 0)})

        # Whitewater detection (works on both dark boreal water AND clear turquoise Gaspé water,
        # while strictly EXCLUDING dry warm-tan gravel/sand bars!)
        self.sees_white = dark < 95.0
        if self.sees_white:
            if dark < 65.0:
                darkpix = L <= dark + 42.0
                around = ndimage.uniform_filter(darkpix.astype(np.float32), 9)
                water &= darkpix | (around >= 0.35)
            g_max = min(14.0, float(np.percentile(G[seed_l], 50)) - 3.0)
            peak = ndimage.maximum_filter(raw_l, 3)
            # Foam is neutral/cool white (not warm tan gravel where R >> B) and never inside self.bare
            cool_neutral = BR >= min(-10.0, water_br - 10.0)
            bright = (peak >= max(160.0, dark + 95.0)) & (G <= g_max) & cool_neutral & ~self.bare & (dout <= 75.0)
            white = bright & ndimage.binary_dilation(water, iterations=3)
            for _ in range(60):
                grown = bright & ndimage.binary_dilation(white | water, iterations=3)
                if grown.sum() == white.sum():
                    break
                white = grown
            mixed = (
                ndimage.binary_dilation(white, iterations=3)
                & ndimage.binary_dilation(water, iterations=3)
                & ~typical
                & ~self.bare
                & cool_neutral
                & (G <= g_max + 4.0)
            )
            self.white = white | (mixed & ~water)
            water = water | self.white
            self.white = self.white | (mixed & water)

        # Clean specks & small holes
        lab, n = ndimage.label(water)
        if n:
            sizes = ndimage.sum(water, lab, index=np.arange(1, n + 1))
            keep = np.zeros(n + 1, bool)
            keep[1:] = sizes >= 400.0 / (m * m)
            water = keep[lab]
        lab, n = ndimage.label(~water)
        if n:
            sizes = ndimage.sum(~water, lab, index=np.arange(1, n + 1))
            fill = np.zeros(n + 1, bool)
            fill[1:] = sizes < 100.0 / (m * m)
            water = water | fill[lab]

        self.white &= water
        self.sure_land |= self.bare & ~water
        if self.sees_white:
            inner = ndimage.distance_transform_edt(water) * m >= 4.0
            calm_t = float(np.percentile(T[inner], 50)) if inner.any() else 2.0
            self.rough = inner & (T >= max(5.0, 3.0 * calm_t + 2.0)) & (L >= dark + 10.0)

        stray = float(water[dout >= 120.0].mean()) if (dout >= 120.0).any() else 0.0
        self.quality.update(
            {
                "water_far_from_map": round(stray, 3),
                "water_share_of_map_band": round(float(water[self.map_water].mean()), 2),
            }
        )
        if sep < 0.25 or stray > 0.14:
            self.quality["why_map"] = "water and land look alike"
            self.white[:] = False
            self.rough[:] = False
            self.sees_white = False
            return None
        return water

    def _finish(self) -> None:
        m = self.m
        if self.source == "map":
            self.sure_land = ~self.water
        self.unclear = ~self.water & ~self.sure_land
        self.depth = ndimage.distance_transform_edt(self.water) * m
        self.depth_s = ndimage.gaussian_filter(self.depth, 1.5)
        eff = np.minimum(self.depth, DEEP_M) + 0.25 * np.maximum(self.depth - DEEP_M, 0.0)
        cost = np.where(
            self.water,
            1.0 + 40.0 / (4.0 + eff),
            np.where(self.unclear, UNCLEAR_COST, LAND_COST),
        )
        cost = np.where(self.white & self.water, cost * WHITE_DISCOUNT, cost)
        # Gentle hydrography-corridor guard: discourage shortcuts far outside mapped water
        if self.map_water.any():
            dout_map = ndimage.distance_transform_edt(~self.map_water) * m
            cost = cost * (1.0 + 0.05 * np.maximum(0.0, dout_map - 28.0))
        self.cost = cost
        self.band = ndimage.distance_transform_edt(~self.water) * m <= SEARCH_BAND_M

    def deep_point(self, x: float, y: float, reach_m: float = 180.0) -> tuple[float, float] | None:
        c, r = self.to_px(x, y)
        c0, r0 = int(math.floor(c)), int(math.floor(r))
        k = int(reach_m / self.m)
        a, b = max(0, r0 - k), min(self.h, r0 + k + 1)
        d, e = max(0, c0 - k), min(self.w, c0 + k + 1)
        if a >= b or d >= e:
            return None
        rows, cols = np.mgrid[a:b, d:e]
        inside = (rows - r0) ** 2 + (cols - c0) ** 2 <= k * k
        win = np.where(inside, self.depth[a:b, d:e], 0.0)
        if win.max() <= 0.0:
            return None
        j = np.unravel_index(int(np.argmax(win)), win.shape)
        return self.to_utm(d + j[1] + 0.5, a + j[0] + 0.5)

    def snap_via_point(self, x: float, y: float, max_snap_m: float = 8.0) -> tuple[float, float] | None:
        """Preserve an explicit reviewer `channel_via` coordinate if it is already on water;
        otherwise snap at most `max_snap_m` (default 8 m) to the NEAREST water pixel — NEVER
        jumping 40 m onto a gravel bar, bank, or bridge abutment!
        """
        c, r = self.to_px(x, y)
        c0, r0 = int(round(c)), int(round(r))
        if not (0 <= r0 < self.h and 0 <= c0 < self.w):
            return None
        if self.water[r0, c0]:
            return (float(x), float(y))
        k = max(1, int(math.ceil(max_snap_m / self.m)))
        a, b = max(0, r0 - k), min(self.h, r0 + k + 1)
        d, e = max(0, c0 - k), min(self.w, c0 + k + 1)
        win = self.water[a:b, d:e]
        if not win.any():
            # Allow slight fallback onto low-cost map_water within max_snap_m
            win_m = self.map_water[a:b, d:e]
            if not win_m.any():
                return None
            ys, xs = np.nonzero(win_m)
        else:
            ys, xs = np.nonzero(win)
        dd = (ys + a - r0) ** 2 + (xs + d - c0) ** 2
        best_i = int(np.argmin(dd))
        if math.sqrt(float(dd[best_i])) * self.m > max_snap_m + 1e-6:
            return None
        return self.to_utm(float(xs[best_i] + d) + 0.5, float(ys[best_i] + a) + 0.5)

    def trace(
        self,
        start_utm: tuple[float, float],
        end_utm: tuple[float, float],
        wide_band: bool = False,
    ) -> tuple[LineString | None, float]:
        """8-connected Dijkstra shortest path through mid-channel cost surface."""
        H, W = self.h, self.w
        band = np.ones((H, W), bool) if wide_band else self.band
        sc, sr = self.to_px(*start_utm)
        ec, er = self.to_px(*end_utm)
        sc0, sr0 = int(np.clip(round(sc), 0, W - 1)), int(np.clip(round(sr), 0, H - 1))
        ec0, er0 = int(np.clip(round(ec), 0, W - 1)), int(np.clip(round(er), 0, H - 1))
        if not band[sr0, sc0] or not band[er0, ec0]:
            band = np.ones((H, W), bool)

        # Compact node indexing over active band pixels
        idx_map = np.full((H, W), -1, dtype=np.int32)
        ys, xs = np.nonzero(band)
        n_nodes = len(ys)
        if n_nodes < 2:
            return None, 0.0
        idx_map[ys, xs] = np.arange(n_nodes, dtype=np.int32)
        s_node = int(idx_map[sr0, sc0])
        e_node = int(idx_map[er0, ec0])
        if s_node < 0 or e_node < 0 or s_node == e_node:
            return None, 0.0

        rows_l, cols_l, vals_l = [], [], []
        cost = self.cost
        for dy, dx, step_len in (
            (0, 1, 1.0),
            (1, 0, 1.0),
            (1, 1, 1.4142),
            (1, -1, 1.4142),
        ):
            y1 = ys + dy
            x1 = xs + dx
            ok = (y1 >= 0) & (y1 < H) & (x1 >= 0) & (x1 < W)
            u = np.arange(n_nodes, dtype=np.int32)[ok]
            v = idx_map[y1[ok], x1[ok]]
            ok2 = v >= 0
            u, v = u[ok2], v[ok2]
            w_edge = 0.5 * (cost[ys[u], xs[u]] + cost[ys[v], xs[v]]) * step_len
            rows_l.extend([u, v])
            cols_l.extend([v, u])
            vals_l.extend([w_edge, w_edge])

        graph = coo_matrix(
            (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
            shape=(n_nodes, n_nodes),
        ).tocsr()

        dist, pred = dijkstra(graph, directed=False, indices=s_node, return_predecessors=True)
        if not np.isfinite(dist[e_node]):
            return None, 0.0

        path_nodes = []
        cur = e_node
        while cur >= 0:
            path_nodes.append(cur)
            if cur == s_node:
                break
            cur = int(pred[cur])
        if not path_nodes or path_nodes[-1] != s_node:
            return None, 0.0
        path_nodes.reverse()

        py_arr = ys[path_nodes]
        px_arr = xs[path_nodes]
        on_water = float(self.water[py_arr, px_arr].mean())
        coords = [self.to_utm(float(c) + 0.5, float(r) + 0.5) for r, c in zip(py_arr, px_arr)]
        if len(coords) < 2:
            return None, 0.0
        return LineString(coords), on_water

    def white_profile_along(self, line: LineString, step_m: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
        """Sample whitewater/rough-water intensity (0..1) every step_m along a UTM LineString."""
        n = max(2, int(math.ceil(line.length / step_m)) + 1)
        dists = np.linspace(0.0, line.length, n)
        sig = (self.white.astype(np.float32) + 0.45 * self.rough.astype(np.float32)).clip(0.0, 1.0)
        sig = ndimage.gaussian_filter(sig, 2.0)
        vals = np.zeros(n, dtype=np.float32)
        for i, d in enumerate(dists):
            p = line.interpolate(float(d))
            c, r = self.to_px(p.x, p.y)
            ci, ri = int(round(c)), int(round(r))
            if 0 <= ci < self.w and 0 <= ri < self.h:
                vals[i] = sig[ri, ci]
        return dists, vals
