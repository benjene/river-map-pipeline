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

import numpy as np
import pymupdf
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def extract_page_base_image(
    pdf_path: Path | str,
    page_num_1based: int,
    fallback_dpi: int = 200,
) -> tuple[np.ndarray, list[float], dict[str, Any]]:
    """Extract the clean base map raster on `page_num_1based`, oriented to match how
    the page displays (y down, x right), along with `px2pt = [a, b, c, d, e, f]`
    mapping oriented pixel `(x, y)` -> PDF page point `(pt_x, pt_y)`.
    """
    doc = pymupdf.open(str(pdf_path))
    try:
        page = doc[page_num_1based - 1]
        infos = [d for d in page.get_image_info(xrefs=True) if d.get("xref", 0) > 0]
        large = [d for d in infos if d["width"] >= 500 and d["height"] >= 500]

        if not large:
            # Vector / GeoPDF fallback: render page directly
            pix = page.get_pixmap(dpi=fallback_dpi, alpha=False)
            rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
            sx = page.rect.width / pix.width
            sy = page.rect.height / pix.height
            px2pt = [float(sx), 0.0, 0.0, float(sy), float(page.rect.x0), float(page.rect.y0)]
            meta = {
                "source": "rendered_page",
                "page": page_num_1based,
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
        rgb = np.asarray(Image.open(io.BytesIO(raw["image"])).convert("RGB"))
        raw_h, raw_w = rgb.shape[:2]

        # PyMuPDF transform [ta, tb, tc, td, te, tf] maps normalized raw image (u, v) in [0,1]^2
        # -> page points: pt_x = ta*u + tc*v + te, pt_y = tb*u + td*v + tf
        ta, tb, tc, td, te, tf = [float(v) for v in best["transform"]]
        # Raw pixel (px, py) -> page pt:
        # px2pt_raw = [ta/raw_w, tb/raw_w, tc/raw_h, td/raw_h, te, tf]
        flipped_h = False
        flipped_v = False
        rotated_90 = 0

        # Handle axis-aligned 90° swap if off-diagonal dominates
        if abs(tb) + abs(tc) > abs(ta) + abs(td):
            # Transpose raw image: (x', y') = (py, px) -> u = y'/raw_w, v = x'/raw_h
            rgb = np.transpose(rgb, (1, 0, 2)).copy()
            ta, tc = tc, ta
            tb, td = td, tb
            raw_h, raw_w = rgb.shape[:2]
            rotated_90 = 90

        # Ensure positive x-scale (left-to-right) and positive y-scale (top-to-bottom)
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
        meta = {
            "source": "embedded_raster",
            "page": page_num_1based,
            "xref": int(best["xref"]),
            "width": w,
            "height": h,
            "dpi": round(0.5 * (dpi_x + dpi_y), 1),
            "page_width_pt": float(page.rect.width),
            "page_height_pt": float(page.rect.height),
            "bbox_pt": [round(float(v), 3) for v in best["bbox"]],
            "raw_transform": [round(float(v), 4) for v in best["transform"]],
            "flipped_h": flipped_h,
            "flipped_v": flipped_v,
            "rotated_90": rotated_90,
        }
        return rgb, px2pt, meta
    finally:
        doc.close()
