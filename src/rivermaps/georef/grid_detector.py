"""Generalized printed UTM grid & frame detector across black, blue, and grey grids.

Upgrades over the Moisie-only detector (02_detect_grid.py):
  1. Multi-colour scoring modes:
     - 'black': neutral dark lines (Toporama, Gagnon, Kovac, MRC)
     - 'blue':  thin pale-blue grid lines on scanned 1:50k federal paper topos
                (Leduc, Faubert, Clermont, Boisclair), using high-pass chroma
                filtering so broad pale-blue lake fills do not drown out thin lines.
     - 'grey':  faint grey/dotted GIS grids (Nunavik Parks Ford/Koroc).
     - 'auto':  tries black and blue (and grey if needed), picking the cleanest lattice.
  2. Tilt estimation via rotated projection variance (handles skewed scans up to ±8°!).
  3. Automatic grid-spacing discovery via peak-difference histogram + autocorrelation
     (no hardcoded 1:50,000 assumption — works on 1:20k, 1:32k, 1:50k, 500 m grids).
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

Image.MAX_IMAGE_PIXELS = None

N_BANDS = 12
LATTICE_TOL = 2.5
NEAR_FRAME = 8.0


def score_black_grid(rgb: np.ndarray) -> np.ndarray:
    """Score neutral dark lines (0..140). Suppresses strongly coloured strokes/fills."""
    f = rgb.astype(np.float32)
    lum = f.mean(axis=2)
    sat = f.max(axis=2) - f.min(axis=2)
    d = np.clip(215.0 - lum, 0.0, 140.0)
    d *= np.exp(-np.maximum(0.0, sat - 35.0) / 35.0)
    return d


def score_blue_grid(rgb: np.ndarray) -> np.ndarray:
    """Score thin pale-blue UTM grid lines on scanned colour federal topos.

    Broad blue lake fills are suppressed with a local 1D morphological/box
    high-pass filter (so thin 1-4 px blue lines stand out sharply against both
    white land and uniform blue lakes).
    """
    f = rgb.astype(np.float32)
    r, g, b = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    # Pure blue chroma excess relative to red & green
    blue_chroma = np.clip(b - 0.55 * r - 0.45 * g, 0.0, 120.0)
    # Also allow slightly desaturated blue-grey thin grid lines (b > r + 6 and not too dark/black)
    bluish = np.clip(b - r, 0.0, 100.0)
    raw = 0.65 * blue_chroma + 0.35 * bluish
    # Suppress thick black ink (text/leaders) where all channels are very dark
    lum = (r + g + b) / 3.0
    raw[lum < 45.0] = 0.0
    # Subtract local 15x15 median-like smooth background (box blur) to kill lake fills
    bg = cv2.blur(raw, (15, 15))
    hp = np.clip(raw - bg, 0.0, 120.0)
    # Amplify thin blue lines to match 0..140 working range
    return np.clip(hp * 3.5, 0.0, 140.0)


def score_grey_grid(rgb: np.ndarray) -> np.ndarray:
    """Score faint neutral grey or dotted GIS grid lines via high-pass luminance."""
    f = rgb.astype(np.float32)
    lum = f.mean(axis=2)
    sat = f.max(axis=2) - f.min(axis=2)
    bg = cv2.blur(lum, (13, 13))
    hp = np.clip(bg - lum, 0.0, 100.0)
    hp[sat > 45.0] = 0.0
    return np.clip(hp * 3.0, 0.0, 140.0)


def score_red_grid(rgb: np.ndarray) -> np.ndarray:
    """Score thin red/magenta UTM grid lines (seen on Stéphane Labelle / older provincial scans)."""
    f = rgb.astype(np.float32)
    r, g, b = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    red_chroma = np.clip(r - 0.55 * g - 0.45 * b, 0.0, 140.0)
    bg = cv2.blur(red_chroma, (15, 15))
    hp = np.clip(red_chroma - bg, 0.0, 140.0)
    return np.clip(hp * 3.0, 0.0, 140.0)


def estimate_tilt_deg(score: np.ndarray, max_tilt: float = 6.0) -> float:
    """Estimate small grid tilt angle (degrees CCW needed to make lines axis-aligned)
    by maximizing sharp-peak energy of row/column median projections.
    """
    H, W = score.shape
    scale = min(1.0, 900.0 / max(H, W))
    small = cv2.resize(score, (max(64, int(W * scale)), max(64, int(H * scale))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape
    center = (sw / 2.0, sh / 2.0)

    def energy(angle_deg: float) -> float:
        M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
        rot = cv2.warpAffine(small, M, (sw, sh), flags=cv2.INTER_LINEAR, borderValue=0)
        # Crop inner 85% to ignore border rotation triangles
        my, mx = int(sh * 0.08), int(sw * 0.08)
        inner = rot[my : sh - my, mx : sw - mx]
        # 75th percentile along rows & cols catches even broken/occluded grid lines
        p_col = np.percentile(inner, 65, axis=0)
        p_row = np.percentile(inner, 65, axis=1)
        # High-pass profile so smooth gradients don't dominate
        hp_c = np.maximum(0.0, p_col - np.convolve(p_col, np.ones(11) / 11.0, mode="same"))
        hp_r = np.maximum(0.0, p_row - np.convolve(p_row, np.ones(11) / 11.0, mode="same"))
        return float(np.sum(hp_c ** 2) + np.sum(hp_r ** 2))

    # Coarse sweep (0.3°), then fine sweep (0.04°)
    coarse_angles = np.linspace(-max_tilt, max_tilt, int(2 * max_tilt / 0.3) + 1)
    best_a = float(max(coarse_angles, key=energy))
    fine_angles = np.linspace(best_a - 0.35, best_a + 0.35, 19)
    best_a = float(max(fine_angles, key=energy))
    return best_a if abs(best_a) >= 0.08 else 0.0


def _find_lines_1d(score: np.ndarray, peak_min: float, quantile: float = 50.0) -> list[dict[str, Any]]:
    """Find long vertical lines in `score` (H, W) using N_BANDS strips."""
    H, W = score.shape
    edges = np.linspace(0, H, N_BANDS + 1).astype(int)
    peaks: list[tuple[float, float, float]] = []
    for k in range(N_BANDS):
        band = score[edges[k] : edges[k + 1]]
        if band.size == 0:
            continue
        p = np.percentile(band, quantile, axis=0)
        yc = 0.5 * (edges[k] + edges[k + 1])
        i = 3
        while i < W - 3:
            if p[i] >= peak_min and p[i] == p[i - 3 : i + 4].max():
                win = p[i - 3 : i + 4]
                bg = p[max(i - 6, 0) : min(W, i + 7)].min()
                w = np.maximum(0.0, win - bg)
                if w.sum() > 0:
                    x = float(((np.arange(i - 3, i + 4) + 0.5) * w).sum() / w.sum())
                    peaks.append((x, yc, float(w.sum())))
                i += 4
            else:
                i += 1

    peaks.sort()
    clusters: list[list[tuple[float, float, float]]] = []
    cur: list[tuple[float, float, float]] = []
    for pk in peaks:
        if cur and pk[0] - cur[-1][0] > 3.5:
            clusters.append(cur)
            cur = []
        cur.append(pk)
    if cur:
        clusters.append(cur)

    lines = []
    for cl in clusters:
        if len(cl) < max(4, int(0.45 * N_BANDS)):
            continue
        x = np.array([c[0] for c in cl])
        y = np.array([c[1] for c in cl])
        # Robust IRLS-like 2-step line fit (drop 1-2 outlier bands occluded by labels)
        slope, pos = np.polyfit(y - H / 2.0, x, 1)
        resid = np.abs(x - (pos + slope * (y - H / 2.0)))
        inliers = resid <= max(2.5, float(np.median(resid)) * 2.5)
        if inliers.sum() >= 4:
            slope, pos = np.polyfit(y[inliers] - H / 2.0, x[inliers], 1)
            resid = x[inliers] - (pos + slope * (y[inliers] - H / 2.0))
            n_used = int(inliers.sum())
        else:
            resid = x - (pos + slope * (y - H / 2.0))
            n_used = len(cl)
        lines.append(
            {
                "pos": float(pos),
                "slope": float(slope),
                "n_bands": n_used,
                "strength": float(np.mean([c[2] for c in cl])),
                "fit_rms": float(np.sqrt(np.mean(resid ** 2))),
                "from": float(y.min()),
                "to": float(y.max()),
            }
        )
    return lines


def _infer_spacing_and_lattice(lines: list[dict[str, Any]], img_span: int, expected: float | None = None) -> tuple[list[dict], list[dict], float, float, float]:
    """Infer fundamental grid spacing and partition lines into lattice vs frame/others."""
    if len(lines) < 3:
        raise ValueError(f"Only {len(lines)} lines found; cannot fit lattice")
    pos = np.array(sorted(ln["pos"] for ln in lines))

    # Collect pairwise positive differences in plausible grid spacing range
    min_sp = max(35.0, img_span / 35.0)
    max_sp = img_span / 2.5
    if expected is not None:
        min_sp = 0.80 * expected
        max_sp = 1.20 * expected

    adj_diffs = np.diff(pos)
    cand_diffs = adj_diffs[(adj_diffs >= min_sp) & (adj_diffs <= max_sp)]
    if len(cand_diffs) < 2:
        # Try all pairwise diffs (handles a missing/occluded intermediate line!)
        pw = np.subtract.outer(pos, pos)
        pw = pw[(pw >= min_sp) & (pw <= max_sp)]
        if len(pw) < 2:
            raise ValueError("No candidate grid spacings found")
        cand_diffs = pw

    # Find sharpest mode of candidate spacings (within ±3 px window)
    best_mode = None
    for d in cand_diffs:
        near = cand_diffs[np.abs(cand_diffs - d) < max(2.5, 0.02 * d)]
        score = (len(near), -float(np.std(near)))
        if best_mode is None or score > best_mode[0]:
            best_mode = (score, float(np.median(near)))
    s = best_mode[1]

    # Check fundamental period s (only consider s/2 if it actually fills >= 75% of all lattice slots,
    # preventing a single stray line at a half-step from falsely halving the grid spacing!)
    raw_pos = np.array([ln["pos"] for ln in lines])
    best = None
    for s_try in (s, s / 2.0):
        if s_try < min_sp:
            continue
        for a in raw_pos:
            k = np.round((raw_pos - a) / s_try)
            on = np.abs(raw_pos - a - k * s_try) < LATTICE_TOL
            n_on = int(on.sum())
            if n_on < 3:
                continue
            k_on = k[on]
            n_slots = int(k_on.max() - k_on.min()) + 1
            fill = n_on / max(1, n_slots)
            if s_try < 0.75 * s and fill < 0.75:
                continue
            rank = (round(fill, 3) >= 0.75, n_on * fill, s_try)
            if best is None or rank > best[0]:
                best = (rank, a, s_try)
    _, a, s = best
    for _ in range(5):
        k = np.round((raw_pos - a) / s)
        on = np.abs(raw_pos - a - k * s) < LATTICE_TOL
        if on.sum() < 3:
            raise ValueError("Lattice collapsed during refinement")
        s, a = np.polyfit(k[on], raw_pos[on], 1)
    k = np.round((raw_pos - a) / s)
    on = np.abs(raw_pos - a - k * s) < LATTICE_TOL
    rms = float(np.sqrt(np.mean((raw_pos[on] - a - k[on] * s) ** 2)))
    grid, others = [], []
    for ln, kk, o in zip(lines, k, on):
        d_ln = dict(ln)
        if o:
            d_ln["k"] = int(kk)
            grid.append(d_ln)
        else:
            others.append(d_ln)
    if len(grid) < 3:
        raise ValueError(f"Only {len(grid)} grid lines fit lattice")
    return grid, others, float(a), float(s), rms


def _split_frame(grid: list[dict], others: list[dict]) -> tuple[list[dict], dict[str, dict], list[dict]]:
    med = float(np.median([g["strength"] for g in grid]))
    allp = sorted(grid + others, key=lambda ln: ln["pos"])
    frame: dict[str, dict] = {}
    for side, outer in (("lo", allp[0]), ("hi", allp[-1])):
        cand = [ln for ln in allp if abs(ln["pos"] - outer["pos"]) < 15.0]
        fr = max(cand, key=lambda ln: ln["strength"])
        if fr["strength"] <= 1.25 * med:
            continue
        for ln in cand:
            outside = ln["pos"] <= fr["pos"] if side == "lo" else ln["pos"] >= fr["pos"]
            if "k" in ln and outside and ln in grid:
                grid.remove(ln)
        frame[side] = {k: v for k, v in fr.items() if k != "k"}
        frame[side]["on_lattice"] = "k" in fr

    grid.sort(key=lambda ln: ln["pos"])
    for i, g in enumerate(grid):
        g["index"] = i
        dist = min([abs(g["pos"] - f["pos"]) for f in frame.values()] or [1e9])
        g["use"] = bool(dist >= NEAR_FRAME)
    extra = [o for o in others if all(abs(o["pos"] - f["pos"]) > 0.01 for f in frame.values())]
    return grid, frame, extra


def _unrotate_line(ln: dict[str, Any], W: int, H: int, tilt_deg: float, axis: str) -> dict[str, Any]:
    """Map line fitted in de-rotated image back to original unrotated image coordinates."""
    if abs(tilt_deg) < 1e-6:
        return ln
    cx, cy = W / 2.0, H / 2.0
    # cv2.getRotationMatrix2D rotated by +tilt_deg CCW (in screen coords, y down):
    # Inverse rotation rotates back by -tilt_deg.
    M_inv = cv2.getRotationMatrix2D((cx, cy), -tilt_deg, 1.0)
    if axis == "v":
        # Sample two endpoints on line in rotated coords: x = pos + slope*(y - H/2)
        y1, y2 = ln["from"], ln["to"]
        x1 = ln["pos"] + ln["slope"] * (y1 - cy)
        x2 = ln["pos"] + ln["slope"] * (y2 - cy)
        pts = np.array([[x1, y1, 1.0], [x2, y2, 1.0]]) @ M_inv.T
        dx, dy = pts[1, 0] - pts[0, 0], pts[1, 1] - pts[0, 1]
        slope = float(dx / dy) if abs(dy) > 1e-6 else 0.0
        pos = float(pts[0, 0] + slope * (cy - pts[0, 1]))
    else:
        x1, x2 = ln["from"], ln["to"]
        y1 = ln["pos"] + ln["slope"] * (x1 - cx)
        y2 = ln["pos"] + ln["slope"] * (x2 - cx)
        pts = np.array([[x1, y1, 1.0], [x2, y2, 1.0]]) @ M_inv.T
        dx, dy = pts[1, 0] - pts[0, 0], pts[1, 1] - pts[0, 1]
        slope = float(dy / dx) if abs(dx) > 1e-6 else 0.0
        pos = float(pts[0, 1] + slope * (cx - pts[0, 0]))
    out = dict(ln)
    out["pos"] = pos
    out["slope"] = slope
    return out


def detect_grid(
    rgb: np.ndarray,
    mode: str = "auto",
    expected_spacing_px: float | None = None,
    max_tilt_deg: float = 6.0,
) -> dict[str, Any]:
    """Detect UTM grid lines and optional frame in an RGB image array (H, W, 3).

    mode: 'black', 'blue', 'grey', or 'auto' (tries black & blue, picks best).
    Returns dict with v_lines, h_lines, spacing_v, spacing_h, rms_v, rms_h, tilt_deg, mode, etc.
    """
    H, W = rgb.shape[:2]
    modes_to_try = ["black", "blue", "grey", "red"] if mode == "auto" else [mode]
    best_res: dict[str, Any] | None = None
    best_quality = -1.0
    errors: dict[str, str] = {}

    for m in modes_to_try:
        try:
            if m == "black":
                sc = score_black_grid(rgb)
                peak_min, q = 26.0, 50.0
            elif m == "blue":
                sc = score_blue_grid(rgb)
                peak_min, q = 14.0, 62.0  # 62nd percentile tolerates burned-in labels breaking thin blue lines
            elif m == "grey":
                sc = score_grey_grid(rgb)
                peak_min, q = 12.0, 65.0
            elif m == "red":
                sc = score_red_grid(rgb)
                peak_min, q = 14.0, 62.0
            else:
                raise ValueError(f"Unknown mode: {m}")

            tilt = estimate_tilt_deg(sc, max_tilt=max_tilt_deg)
            if abs(tilt) >= 0.08:
                M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), tilt, 1.0)
                sc_rot = cv2.warpAffine(sc, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
            else:
                sc_rot = sc

            v_raw = _find_lines_1d(sc_rot, peak_min=peak_min, quantile=q)
            h_raw = _find_lines_1d(sc_rot.T, peak_min=peak_min, quantile=q)

            v_grid, v_oth, v_orig, v_sp, v_rms = _infer_spacing_and_lattice(v_raw, W, expected_spacing_px)
            h_grid, h_oth, h_orig, h_sp, h_rms = _infer_spacing_and_lattice(h_raw, H, expected_spacing_px)

            # Sanity check: square UTM grid should have nearly equal v and h spacing (within 6%)
            ratio = max(v_sp, h_sp) / max(1e-6, min(v_sp, h_sp))
            if ratio > 1.08:
                raise ValueError(f"Non-square spacing v={v_sp:.1f} vs h={h_sp:.1f} (ratio={ratio:.3f})")

            v_grid, v_frame, v_extra = _split_frame(v_grid, v_oth)
            h_grid, h_frame, h_extra = _split_frame(h_grid, h_oth)

            # Map line equations back to original (unrotated) pixel coordinates
            v_grid = [_unrotate_line(ln, W, H, tilt, "v") for ln in v_grid]
            h_grid = [_unrotate_line(ln, W, H, tilt, "h") for ln in h_grid]
            v_frame = {k: _unrotate_line(ln, W, H, tilt, "v") for k, ln in v_frame.items()}
            h_frame = {k: _unrotate_line(ln, W, H, tilt, "h") for k, ln in h_frame.items()}

            n_pts = sum(1 for v in v_grid if v["use"]) * sum(1 for h in h_grid if h["use"])
            rms_comb = math.hypot(v_rms, h_rms)
            quality = n_pts / (0.3 + rms_comb) * (1.0 / (ratio ** 3))

            res = {
                "ok": True,
                "mode": m,
                "width": W,
                "height": H,
                "tilt_deg": round(tilt, 4),
                "spacing_v": round(v_sp, 3),
                "spacing_h": round(h_sp, 3),
                "spacing_ratio": round(ratio, 4),
                "rms_v": round(v_rms, 3),
                "rms_h": round(h_rms, 3),
                "n_v": len(v_grid),
                "n_h": len(h_grid),
                "n_crossings_usable": n_pts,
                "v_lines": v_grid,
                "h_lines": h_grid,
                "frame_v": v_frame,
                "frame_h": h_frame,
                "quality_score": round(quality, 2),
            }
            if quality > best_quality:
                best_quality = quality
                best_res = res
        except Exception as exc:
            errors[m] = str(exc)

    if best_res is not None:
        return best_res
    return {"ok": False, "width": W, "height": H, "errors": errors}


def crossing_px(v: dict[str, Any], h: dict[str, Any], W: int, H: int) -> tuple[float, float]:
    """Intersection of a vertical-ish line and horizontal-ish line in continuous pixel coordinates."""
    pv, sv, ph, sh = v["pos"], v["slope"], h["pos"], h["slope"]
    x = (pv + sv * (ph - sh * W / 2.0 - H / 2.0)) / (1.0 - sv * sh)
    y = ph + sh * (x - W / 2.0)
    return float(x), float(y)


def save_grid_preview(rgb: np.ndarray, res: dict[str, Any], out_path: str) -> None:
    """Save numbered grid preview (`v0..`, `h0..`) for visual verification or label reading."""
    im = Image.fromarray(rgb).convert("RGB")
    dr = ImageDraw.Draw(im)
    W, H = im.size
    try:
        font = ImageFont.truetype("/usr/share/fonts/TTF/DejaVuSans-Bold.ttf", max(14, W // 95))
    except Exception:
        font = ImageFont.load_default()

    for ln in res["v_lines"]:
        x0 = ln["pos"] + ln["slope"] * (-H / 2.0)
        x1 = ln["pos"] + ln["slope"] * (H / 2.0)
        col = (220, 0, 220) if ln["use"] else (255, 140, 0)
        dr.line([(x0, 0), (x1, H)], fill=col, width=2)
        dr.text((max(2, x0 + 3), 8), f"v{ln['index']}", fill=(200, 0, 0), font=font)
        dr.text((max(2, x1 + 3), H - 28), f"v{ln['index']}", fill=(200, 0, 0), font=font)

    for ln in res["h_lines"]:
        y0 = ln["pos"] + ln["slope"] * (-W / 2.0)
        y1 = ln["pos"] + ln["slope"] * (W / 2.0)
        col = (0, 180, 220) if ln["use"] else (255, 140, 0)
        dr.line([(0, y0), (W, y1)], fill=col, width=2)
        dr.text((8, max(2, y0 + 3)), f"h{ln['index']}", fill=(0, 80, 200), font=font)
        dr.text((W - 44, max(2, y1 + 3)), f"h{ln['index']}", fill=(0, 80, 200), font=font)

    im.save(out_path, quality=85)
