"""Extract the largest clean base map image from a PDF page in exact page-drawn orientation,
preserving the sub-pixel `px2pt` affine transform from image pixels to PDF page points.

Handles:
  - Embedded images inside Form XObjects (LibreOffice / OpenOffice Writer: Leduc, Faubert, Gagnon)
  - Vertically / horizontally flipped PDF image CTM matrices (e.g. Goutier Bonaventure: td < 0)
  - 90° / 180° / 270° rotated PDF image matrices
  - Clean fallback to high-DPI page rendering when no single large base raster exists (e.g. GeoPDF / vector)
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymupdf
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def _rect_overlap_frac(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / min(area_a, area_b)


def _orient_raw_image(
    rgb: np.ndarray,
    transform: list[float],
) -> tuple[np.ndarray, list[float], bool, bool, int, float]:
    """Orient an extracted PDF raster into page-drawn (x right, y down) orientation
    and return (rgb, px2pt, flipped_h, flipped_v, rotated_90, mean_dpi).
    """
    ta, tb, tc, td, te, tf = [float(v) for v in transform]
    flipped_h = False
    flipped_v = False
    rotated_90 = 0

    if abs(tb) + abs(tc) > abs(ta) + abs(td):
        rgb = np.transpose(rgb, (1, 0, 2)).copy()
        ta, tc = tc, ta
        tb, td = td, tb
        rotated_90 = 90

    if ta < 0:
        rgb = rgb[:, ::-1].copy()
        te = te + ta
        ta = -ta
        tb = -tb
        flipped_h = True
    if td < 0:
        rgb = rgb[::-1, :].copy()
        tf = tf + td
        tc = -tc
        td = -td
        flipped_v = True

    h, w = rgb.shape[:2]
    px2pt = [ta / w, tb / w, tc / h, td / h, te, tf]
    dpi_x = 72.0 * w / max(1e-6, abs(ta))
    dpi_y = 72.0 * h / max(1e-6, abs(td))
    return rgb, px2pt, flipped_h, flipped_v, rotated_90, 0.5 * (dpi_x + dpi_y)


def extract_page_base_image(
    pdf_path: Path | str,
    page_num_1based: int,
    fallback_dpi: int = 200,
) -> tuple[np.ndarray, list[float], dict[str, Any]]:
    """Extract the clean base map raster on `page_num_1based`, oriented in the page's
    unrotated MediaBox/CropBox point coordinate space (`page.set_rotation(0)` so
    `get_image_info`, `get_pixmap`, and `get_text` share one identical frame!).
    Automatically stitches tiled multi-strip base rasters (e.g. Saint-Maurice p3/p4).
    """
    doc = pymupdf.open(str(pdf_path))
    try:
        page = doc[page_num_1based - 1]
        orig_rot = int(page.rotation)
        if orig_rot != 0:
            page.set_rotation(0)
        infos = [d for d in page.get_image_info(xrefs=True) if d.get("xref", 0) > 0]
        # Deduplicate repeated identical image placements (same xref + bbox)
        seen_keys: set[tuple[int, int, int, int, int]] = set()
        large: list[dict[str, Any]] = []
        for d in infos:
            if d["width"] < 500 or d["height"] < 500:
                continue
            bx = tuple(int(round(v)) for v in d["bbox"])
            key = (int(d["xref"]), bx[0], bx[1], bx[2], bx[3])
            if key in seen_keys:
                continue
            seen_keys.add(key)
            large.append(d)

        if not large:
            # Vector / GeoPDF fallback: render page directly in unrotated page.rect space
            pix = page.get_pixmap(dpi=fallback_dpi, alpha=False)
            rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
            sx = page.rect.width / pix.width
            sy = page.rect.height / pix.height
            px2pt = [float(sx), 0.0, 0.0, float(sy), float(page.rect.x0), float(page.rect.y0)]
            meta = {
                "source": "rendered_page",
                "page": page_num_1based,
                "page_rotation_orig": orig_rot,
                "width": pix.width,
                "height": pix.height,
                "dpi": fallback_dpi,
                "page_width_pt": float(page.rect.width),
                "page_height_pt": float(page.rect.height),
                "flipped_h": False,
                "flipped_v": False,
                "rotated_90": 0,
            }
            return rgb, px2pt, meta

        # Pick largest placed image by page area (tiebreak by pixel count)
        def area(d: dict) -> tuple[float, int]:
            x0, y0, x1, y1 = d["bbox"]
            return (abs((x1 - x0) * (y1 - y0)), d["width"] * d["height"])

        best = max(large, key=area)
        raw = doc.extract_image(best["xref"])
        best_rgb = np.asarray(Image.open(io.BytesIO(raw["image"])).convert("RGB"))
        best_rgb, best_px2pt, flipped_h, flipped_v, rotated_90, best_dpi = _orient_raw_image(
            best_rgb, best["transform"]
        )

        # Check for adjacent tiled base-map strips (same resolution within 25%, <25% overlap with best,
        # NOT a small inset diagram inside a full-page map!)
        best_bb = tuple(float(v) for v in best["bbox"])
        strips: list[tuple[np.ndarray, list[float], tuple[float, float, float, float], dict[str, Any]]] = [
            (best_rgb, best_px2pt, best_bb, best)
        ]
        for other in large:
            if other is best:
                continue
            obb = tuple(float(v) for v in other["bbox"])
            if _rect_overlap_frac(best_bb, obb) >= 0.25:
                continue
            # Also require strip to not heavily overlap already-selected strips
            if any(_rect_overlap_frac(s[2], obb) >= 0.25 for s in strips):
                continue
            oraw = doc.extract_image(other["xref"])
            orgb = np.asarray(Image.open(io.BytesIO(oraw["image"])).convert("RGB"))
            orgb, opx2pt, _, _, _, odpi = _orient_raw_image(orgb, other["transform"])
            if 0.75 * best_dpi <= odpi <= 1.33 * best_dpi:
                strips.append((orgb, opx2pt, obb, other))

        if len(strips) > 1:
            # Composite all adjacent base-map strips cleanly onto one unified canvas at best_dpi
            pt_per_px = 72.0 / best_dpi
            ux0 = min(s[2][0] for s in strips)
            uy0 = min(s[2][1] for s in strips)
            ux1 = max(s[2][2] for s in strips)
            uy1 = max(s[2][3] for s in strips)
            out_w = max(1, int(round((ux1 - ux0) / pt_per_px)))
            out_h = max(1, int(round((uy1 - uy0) / pt_per_px)))
            canvas = np.full((out_h, out_w, 3), 255, dtype=np.uint8)
            for srgb, spx2pt, _, _ in strips:
                # Map strip pixel (x, y) -> page pt -> canvas pixel (cx, cy)
                a, b, c, d_m, e, f = spx2pt
                M = np.array(
                    [
                        [a / pt_per_px, c / pt_per_px, (e - ux0) / pt_per_px],
                        [b / pt_per_px, d_m / pt_per_px, (f - uy0) / pt_per_px],
                    ],
                    dtype=np.float32,
                )
                warped_s = cv2.warpAffine(srgb, M, (out_w, out_h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
                sh, sw = srgb.shape[:2]
                mask_s = cv2.warpAffine(
                    np.full((sh, sw), 255, dtype=np.uint8), M, (out_w, out_h), flags=cv2.INTER_NEAREST, borderValue=0
                )
                canvas[mask_s > 128] = warped_s[mask_s > 128]
            px2pt = [pt_per_px, 0.0, 0.0, pt_per_px, ux0, uy0]
            meta = {
                "source": "embedded_raster_mosaic",
                "n_strips": len(strips),
                "page": page_num_1based,
                "page_rotation_orig": orig_rot,
                "xref": int(best["xref"]),
                "width": out_w,
                "height": out_h,
                "dpi": round(best_dpi, 1),
                "page_width_pt": float(page.rect.width),
                "page_height_pt": float(page.rect.height),
                "bbox_pt": [round(ux0, 3), round(uy0, 3), round(ux1, 3), round(uy1, 3)],
                "flipped_h": flipped_h,
                "flipped_v": flipped_v,
                "rotated_90": rotated_90,
            }
            return canvas, px2pt, meta

        h, w = best_rgb.shape[:2]
        meta = {
            "source": "embedded_raster",
            "page": page_num_1based,
            "page_rotation_orig": orig_rot,
            "xref": int(best["xref"]),
            "width": w,
            "height": h,
            "dpi": round(best_dpi, 1),
            "page_width_pt": float(page.rect.width),
            "page_height_pt": float(page.rect.height),
            "bbox_pt": [round(float(v), 3) for v in best["bbox"]],
            "raw_transform": [round(float(v), 4) for v in best["transform"]],
            "flipped_h": flipped_h,
            "flipped_v": flipped_v,
            "rotated_90": rotated_90,
        }
        return best_rgb, best_px2pt, meta
    finally:
        doc.close()
