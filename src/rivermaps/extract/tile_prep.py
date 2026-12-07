"""Universal Stage 2 tile prepper: renders any georeferenced PDF sheet (layered OR burned-in!)
onto crisp north-up UTM tiles with exact UTM margin coordinate rulers & grid ticks, plus
optional PDF text-layer hints transformed via `pt2utm`.

Works identically across F1 (GeoPDF), F2 (Goutier layered PDFs), F3 (Leduc/Faubert/Clermont),
F4 (Gagnon/Kovac/MRC), F5 (Nunavik), and F6 (non-gridded scale maps).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

from ..config import GUIDES_DIR, get_allmaps_dir, get_cache_dir
from ..georef.affine import aff_apply, aff_compose, aff_invert

Image.MAX_IMAGE_PIXELS = None


def _get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def extract_pdf_text_hints(pdf_path: Path, page_num: int, pt2utm: list[float]) -> list[dict[str, Any]]:
    """Extract PDF text blocks on `page_num` (if any) transformed into exact UTM coordinates."""
    doc = pymupdf.open(str(pdf_path))
    try:
        page = doc[page_num - 1]
        if int(page.rotation) != 0:
            page.set_rotation(0)
        hints = []
        for blk in page.get_text("blocks"):
            x0, y0, x1, y1, txt, *_ = blk
            clean = " ".join((txt or "").split())
            if not clean:
                continue
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            e, n = aff_apply(pt2utm, cx, cy)
            hints.append({"text": clean, "e": round(e, 1), "n": round(n, 1)})
        return hints
    finally:
        doc.close()


def render_annotated_sheet_northup(
    pdf_path: Path,
    sheet_rec: dict[str, Any],
    render_dpi: int = 240,
    out_m_per_px: float = 3.0,
) -> tuple[np.ndarray, float, float, float]:
    """Render the FULL annotated PDF page (including vector labels/leaders/icons) and warp
    north-up onto exact UTM pixel grid (out_m_per_px). Returns (rgb, e_min, n_max, out_m_per_px).
    Supports both single affine `pt2utm` and piecewise seam-split `seam_split` transforms.
    """
    doc = pymupdf.open(str(pdf_path))
    try:
        page = doc[int(sheet_rec["page"]) - 1]
        # Force unrotated MediaBox/CropBox space so pixmap aligns 1:1 with get_image_info() & pt2utm!
        if int(page.rotation) != 0:
            page.set_rotation(0)
        pix = page.get_pixmap(dpi=render_dpi, alpha=False)
        page_rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
        rx0, ry0 = float(page.rect.x0), float(page.rect.y0)
        pw, ph = float(page.rect.width), float(page.rect.height)
    finally:
        doc.close()

    # Map rendered page pixel (rx, ry) -> unrotated page pt -> UTM
    rpx2pt = [pw / page_rgb.shape[1], 0.0, 0.0, ph / page_rgb.shape[0], rx0, ry0]
    frame_utm = sheet_rec["frame_utm"]
    e_min = math.floor(min(p[0] for p in frame_utm) / out_m_per_px) * out_m_per_px
    e_max = math.ceil(max(p[0] for p in frame_utm) / out_m_per_px) * out_m_per_px
    n_min = math.floor(min(p[1] for p in frame_utm) / out_m_per_px) * out_m_per_px
    n_max = math.ceil(max(p[1] for p in frame_utm) / out_m_per_px) * out_m_per_px

    out_w = int(round((e_max - e_min) / out_m_per_px))
    out_h = int(round((n_max - n_min) / out_m_per_px))

    def _warp_with_pt2utm(src_img: np.ndarray, pt2utm_aff: list[float]) -> np.ndarray:
        rpx2utm = aff_compose(pt2utm_aff, rpx2pt)
        a, b, c, d, e, f = rpx2utm
        M = np.array(
            [
                [a / out_m_per_px, c / out_m_per_px, (e - e_min) / out_m_per_px],
                [-b / out_m_per_px, -d / out_m_per_px, (n_max - f) / out_m_per_px],
            ],
            dtype=np.float32,
        )
        return cv2.warpAffine(src_img, M, (out_w, out_h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))

    seam = sheet_rec.get("seam_split")
    if seam and seam.get("pt2utm_lo") and seam.get("pt2utm_hi"):
        # Composite each half of a pasted multi-NTS page using its exact per-half affine!
        w_lo = _warp_with_pt2utm(page_rgb, seam["pt2utm_lo"])
        w_hi = _warp_with_pt2utm(page_rgb, seam["pt2utm_hi"])
        # Build source-space half mask in rendered page pixels using seam split coordinate in page pts
        ph_px, pw_px = page_rgb.shape[:2]
        m_hi = np.zeros((ph_px, pw_px), dtype=np.uint8)
        if seam["axis"] == "y":
            split_pt = float(seam["coord_pt"])
            split_ry = int(round((split_pt - ry0) * ph_px / max(1e-6, ph)))
            m_hi[max(0, split_ry) :, :] = 255
        else:
            split_pt = float(seam["coord_pt"])
            split_rx = int(round((split_pt - rx0) * pw_px / max(1e-6, pw)))
            m_hi[:, max(0, split_rx) :] = 255
        rpx2utm_hi = aff_compose(seam["pt2utm_hi"], rpx2pt)
        a, b, c, d, e, f = rpx2utm_hi
        M_hi = np.array(
            [
                [a / out_m_per_px, c / out_m_per_px, (e - e_min) / out_m_per_px],
                [-b / out_m_per_px, -d / out_m_per_px, (n_max - f) / out_m_per_px],
            ],
            dtype=np.float32,
        )
        m_hi_w = cv2.warpAffine(m_hi, M_hi, (out_w, out_h), flags=cv2.INTER_NEAREST, borderValue=0) > 128
        warped = w_lo.copy()
        warped[m_hi_w] = w_hi[m_hi_w]
    else:
        warped = _warp_with_pt2utm(page_rgb, sheet_rec["pt2utm"])
    return warped, float(e_min), float(n_max), float(out_m_per_px)


def draw_utm_ruler_frame(
    crop: np.ndarray,
    e0: float,
    n1: float,
    m_per_px: float,
    epsg: int,
    title: str,
    grid_step_m: float = 500.0,
) -> Image.Image:
    """Wrap a north-up UTM crop in a crisp margin with exact UTM grid lines & coordinate ticks."""
    H, W = crop.shape[:2]
    margin_l, margin_r, margin_t, margin_b = 78, 78, 56, 46
    canvas = Image.new("RGB", (W + margin_l + margin_r, H + margin_t + margin_b), (250, 250, 250))
    canvas.paste(Image.fromarray(crop), (margin_l, margin_t))
    dr = ImageDraw.Draw(canvas)
    f_hdr = _get_font(15)
    f_tick = _get_font(12)

    e1 = e0 + W * m_per_px
    n0 = n1 - H * m_per_px
    dr.rectangle([0, 0, canvas.width, 28], fill=(25, 35, 50))
    dr.text(
        (10, 6),
        f"{title} | EPSG:{epsg} | E {e0:.0f}..{e1:.0f} | N {n0:.0f}..{n1:.0f} | grid={int(grid_step_m)}m (fine=100m)",
        fill=(255, 255, 140),
        font=f_hdr,
    )

    # Border around map area
    dr.rectangle([margin_l - 1, margin_t - 1, margin_l + W, margin_t + H], outline=(0, 0, 0), width=2)

    # Vertical Easting ticks (fine every 100 m, labelled dashed line every grid_step_m)
    first_100 = math.ceil(e0 / 100.0) * 100.0
    ev = first_100
    while ev <= e1:
        x = margin_l + (ev - e0) / m_per_px
        is_major = abs(ev % grid_step_m) < 1e-3
        tick_len = 10 if is_major else 5
        col = (200, 0, 140) if is_major else (120, 120, 120)
        dr.line([(x, margin_t - tick_len), (x, margin_t)], fill=col, width=2 if is_major else 1)
        dr.line([(x, margin_t + H), (x, margin_t + H + tick_len)], fill=col, width=2 if is_major else 1)
        if is_major:
            # Subtle dotted line across map
            for yy in range(margin_t + 4, margin_t + H - 4, 14):
                dr.line([(x, yy), (x, min(margin_t + H, yy + 4))], fill=(210, 40, 160), width=1)
            lbl = f"{int(round(ev))}"
            dr.text((x - 24, margin_t - 24), lbl, fill=(180, 0, 120), font=f_tick)
            dr.text((x - 24, margin_t + H + 12), lbl, fill=(180, 0, 120), font=f_tick)
        ev += 100.0

    # Horizontal Northing ticks
    first_n100 = math.ceil(n0 / 100.0) * 100.0
    nv = first_n100
    while nv <= n1:
        y = margin_t + (n1 - nv) / m_per_px
        is_major = abs(nv % grid_step_m) < 1e-3
        tick_len = 10 if is_major else 5
        col = (0, 110, 210) if is_major else (120, 120, 120)
        dr.line([(margin_l - tick_len, y), (margin_l, y)], fill=col, width=2 if is_major else 1)
        dr.line([(margin_l + W, y), (margin_l + W + tick_len, y)], fill=col, width=2 if is_major else 1)
        if is_major:
            for xx in range(margin_l + 4, margin_l + W - 4, 14):
                dr.line([(xx, y), (min(margin_l + W, xx + 4), y)], fill=(0, 130, 220), width=1)
            lbl = f"{int(round(nv))}"
            dr.text((4, y - 7), lbl, fill=(0, 90, 190), font=f_tick)
            dr.text((margin_l + W + 12, y - 7), lbl, fill=(0, 90, 190), font=f_tick)
        nv += 100.0

    return canvas


def prepare_sheet_extraction_tiles(
    guide_slug: str,
    sheet_num: int,
    max_tile_px: int = 1500,
    overlap_px: int = 280,
    out_m_per_px: float = 3.0,
) -> dict[str, Any]:
    """Prepare overlapping north-up UTM-gridded JPEG tiles + text hints for one sheet."""
    gdir = GUIDES_DIR / guide_slug
    manifest = json.loads((gdir / "manifest.json").read_text(encoding="utf-8"))
    pdf_path = get_allmaps_dir() / manifest["catalog_row"]["file"]
    sheet_rec = json.loads((gdir / "georef" / f"sheet{sheet_num:02d}.json").read_text(encoding="utf-8"))

    # Adapt resolution so sheets around 6-12 km produce crisp ~1500-2400 px rasters
    f_utm = sheet_rec["frame_utm"]
    span_m = max(
        max(p[0] for p in f_utm) - min(p[0] for p in f_utm),
        max(p[1] for p in f_utm) - min(p[1] for p in f_utm),
    )
    m_per_px = max(out_m_per_px, round(span_m / 2400.0, 2))
    warped, e_min, n_max, m = render_annotated_sheet_northup(pdf_path, sheet_rec, out_m_per_px=m_per_px)
    H, W = warped.shape[:2]

    # Partition into overlapping tiles <= max_tile_px
    def splits(total: int) -> list[tuple[int, int]]:
        if total <= max_tile_px:
            return [(0, total)]
        n_tiles = math.ceil((total - overlap_px) / (max_tile_px - overlap_px))
        step = (total - max_tile_px) / max(1, n_tiles - 1)
        out = []
        for i in range(n_tiles):
            s = int(round(i * step))
            out.append((s, min(total, s + max_tile_px)))
        return out

    xs = splits(W)
    ys = splits(H)
    out_dir = get_cache_dir() / "extract_tiles" / guide_slug / f"sheet{sheet_num:02d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    epsg = int(sheet_rec["epsg"])
    grid_step = 500.0 if span_m <= 10000 else 1000.0

    tiles = []
    t_idx = 0
    for r0, r1 in ys:
        for c0, c1 in xs:
            t_idx += 1
            crop = warped[r0:r1, c0:c1]
            te0 = e_min + c0 * m
            tn1 = n_max - r0 * m
            te1 = e_min + c1 * m
            tn0 = n_max - r1 * m
            im = draw_utm_ruler_frame(
                crop,
                te0,
                tn1,
                m,
                epsg,
                title=f"{guide_slug} sheet {sheet_num:02d} (p{sheet_rec['page']}) tile {t_idx}/{len(xs)*len(ys)}",
                grid_step_m=grid_step,
            )
            tpath = out_dir / f"tile_{t_idx:02d}.jpg"
            im.save(tpath, quality=88)
            tiles.append(
                {
                    "tile_id": f"s{sheet_num:02d}_t{t_idx:02d}",
                    "path": str(tpath),
                    "bbox_utm": [round(te0, 1), round(tn0, 1), round(te1, 1), round(tn1, 1)],
                    "epsg": epsg,
                }
            )

    text_hints = extract_pdf_text_hints(pdf_path, int(sheet_rec["page"]), sheet_rec["pt2utm"])
    return {
        "guide_slug": guide_slug,
        "sheet": sheet_num,
        "page": int(sheet_rec["page"]),
        "epsg": epsg,
        "utm_zone": int(sheet_rec["utm_zone"]),
        "tiles": tiles,
        "text_hints": text_hints,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--guide", required=True)
    ap.add_argument("--sheet", type=int, default=0, help="Sheet number (0 = all sheets)")
    args = ap.parse_args()
    gdir = GUIDES_DIR / args.guide
    if args.sheet > 0:
        sheets = [args.sheet]
    else:
        sheets = sorted(int(p.stem.replace("sheet", "")) for p in (gdir / "georef").glob("sheet*.json"))
    all_info = [prepare_sheet_extraction_tiles(args.guide, s) for s in sheets]
    print(json.dumps(all_info, ensure_ascii=False))


if __name__ == "__main__":
    main()
