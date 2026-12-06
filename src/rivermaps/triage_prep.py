"""Prepare numbered all-page contact sheets and sample pages for visual triage agents."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw

from .config import get_allmaps_dir, get_cache_dir

Image.MAX_IMAGE_PIXELS = None


def render_guide_preview(pdf_path: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(str(pdf_path))
    n = len(doc)

    # 1. All-pages contact sheet (max 5 columns, ~220 px wide thumbs)
    cs_path = out_dir / "contact_sheet.jpg"
    if not cs_path.exists():
        cols = min(5, max(1, n))
        rows = math.ceil(n / cols)
        tw, th = 220, 285
        sheet = Image.new("RGB", (cols * tw, rows * th), (245, 245, 245))
        draw = ImageDraw.Draw(sheet)
        for idx in range(n):
            page = doc[idx]
            zoom = min((tw - 10) / max(1.0, page.rect.width), (th - 26) / max(1.0, page.rect.height))
            pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
            im = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            r, c = divmod(idx, cols)
            x0, y0 = c * tw + 5, r * th + 22
            sheet.paste(im, (x0, y0))
            draw.rectangle([c * tw, r * th, (c + 1) * tw - 1, r * th + 20], fill=(30, 30, 30))
            draw.text((c * tw + 6, r * th + 4), f"p{idx + 1}", fill=(255, 255, 0))
        sheet.save(cs_path, quality=82)

    # 2. 3 readable sample pages (p1, p2, and middle page)
    sample_nums = sorted({p for p in [1, 2, max(1, n // 2 + 1)] if 1 <= p <= n})
    img_paths = [str(cs_path)]
    for p in sample_nums:
        sp = out_dir / f"p{p:03d}.jpg"
        if not sp.exists():
            pix = doc[p - 1].get_pixmap(dpi=105, alpha=False)
            im = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            im.save(sp, quality=85)
        img_paths.append(str(sp))

    txt_parts = []
    for p in range(min(4, n)):
        t = (doc[p].get_text("text") or "").strip()
        if t:
            txt_parts.append(f"--- Page {p + 1} ---\n{t[:1400]}")
    doc.close()
    return {
        "pages": n,
        "images": img_paths,
        "text_excerpt": "\n\n".join(txt_parts)[:4500],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    info = render_guide_preview(args.pdf, args.out_dir)
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
