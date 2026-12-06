"""Stage 0 corpus technical scanner and whitewater-priority wave planner.

Scans all PDFs in ALLMAPS_DIR using GDAL (native GeoPDF detection) and PyMuPDF
(page counts, embedded rasters, grayscale vs colour check, vector path counts,
text layers, NTS topo sheet IDs, datum/UTM/scale mentions, rapid-grade tokens),
joins with catalog/index.csv, and produces:
  - catalog/corpus_scan.csv
  - catalog/corpus_summary.md
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import io
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
from osgeo import gdal, osr
from PIL import Image

from .config import CATALOG_DIR, get_allmaps_dir

gdal.UseExceptions()
gdal.PushErrorHandler("CPLQuietErrorHandler")
Image.MAX_IMAGE_PIXELS = None

# Canadian NTS 1:50,000 sheet regex (Quebec/Labrador/ON/NB zones: 01..35, A..P, 01..16)
NTS_RE = re.compile(
    r"\b((?:1[1-4]|2[1-5]|3[1-5])\s*[A-Pa-p]\s*[/\-]?\s*(?:0[1-9]|1[0-6])(?:\s*[-–]\s*(?:0[1-9]|1[0-6]))?)\b"
)
UTM_ZONE_RE = re.compile(r"\b(?:UTM\s*)?(1[7-9]|2[0-1])\s*([TUVWX])\b|\bzone\s*(1[7-9]|2[0-1])\b", re.I)
SCALE_RE = re.compile(r"\b1\s*[:/]\s*(20|25|30|32|35|40|50|60|100|250)\s*[0]{3}\b")
RAPID_TOKEN_RE = re.compile(
    r"\b(?:R\s*[I1-6V]{1,3}(?:\s*[-+/]\s*[I1-6V]{1,3})?|S\s*[I1-6V]{1,3}|EV|Chutes?|Seuils?|Cascades?)\b"
)
KM_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*km", re.I)
YEAR_RE = re.compile(r"(19[7-9]\d|20[0-2]\d)")

KNOWN_AUTHORS = [
    ("leduc", "Charles Leduc"),
    ("faubert", "André Faubert"),
    ("gagnon", "Roger Gagnon"),
    ("clermont", "Pierre Clermont"),
    ("goutier", "Bernard Goutier"),
    ("boisclair", "Nicolas Boisclair"),
    ("kovac", "Lester Kovac"),
    ("stephane-labelle", "Stéphane Labelle"),
    ("martin-labelle", "Martin Labelle"),
    ("labelle", "Labelle"),
    ("mrc", "MRC Maria-Chapdelaine"),
    ("nunavik", "Nunavik Parks"),
    ("dore", "Guy Doré"),
    ("leclair", "Leclair"),
    ("hudon", "Hudon"),
    ("rousseau", "Rousseau"),
    ("sepaq", "SEPAQ"),
    ("cobaric", "COBARIC"),
    ("parcs-canada", "Parcs Canada"),
    ("rf-", "Réserve faunique / SEPAQ"),
    ("zec", "ZEC"),
    ("parc", "Parc / Organisme"),
    ("saucier", "Bruno Saucier"),
]


def parse_length_km(length_str: str) -> float | None:
    m = KM_RE.search(length_str or "")
    if not m:
        return None
    try:
        return float(m.group(1).replace(",", "."))
    except ValueError:
        return None


def guess_author(filename: str, meta: str) -> str:
    fl = filename.lower()
    # Special case: Papineau-Labelle is a reserve, not author Martin Labelle
    if "papineau-labelle" in fl:
        return "Réserve faunique / SEPAQ"
    for key, label in KNOWN_AUTHORS:
        if key in fl:
            return label
    # Try trailing author in meta (often "<River> <Author Name> <Year>")
    m = re.search(r"([A-ZÉÈÊÀÂÎÔÙÇ][a-zA-Zéèêëàâîïôùûç\-]+(?:\s+[A-ZÉÈÊÀÂÎÔÙÇ][a-zA-Zéèêëàâîïôùûç\-]+){1,2})\s+(?:19|20)\d{2}", meta or "")
    if m:
        return m.group(1)
    return "Other"


def guess_year(filename: str, meta: str) -> int | None:
    hits = YEAR_RE.findall(f"{meta} {filename}")
    if not hits:
        return None
    return max(int(y) for y in hits)


def check_geopdf(pdf_path: Path) -> tuple[bool, str]:
    """Check via GDAL whether PDF carries native GeoPDF spatial reference."""
    try:
        ds = gdal.OpenEx(str(pdf_path), gdal.OF_RASTER | gdal.OF_READONLY)
        if ds is None:
            return False, ""
        wkt = ds.GetProjection() or ""
        gt = ds.GetGeoTransform(can_return_null=True)
        if wkt and gt is not None and gt != (0.0, 1.0, 0.0, 0.0, 0.0, 1.0):
            srs = osr.SpatialReference()
            srs.ImportFromWkt(wkt)
            srs.AutoIdentifyEPSG()
            auth = srs.GetAuthorityName(None)
            code = srs.GetAuthorityCode(None)
            if auth and code:
                return True, f"{auth}:{code}"
            return True, (srs.GetName() or wkt[:40]).replace(",", ";")
    except Exception:
        pass
    return False, ""


def sample_image_color_stats(doc: pymupdf.Document, page_idx: int) -> tuple[str, float, float]:
    """Inspect largest embedded image on a page -> (color_mode, sat_p95, blue_frac)."""
    try:
        page = doc[page_idx]
        imgs = page.get_images(full=True)
        if not imgs:
            return "none", 0.0, 0.0
        # Pick largest by pixel area
        best_xref = max(imgs, key=lambda im: im[2] * im[3])[0]
        raw = doc.extract_image(best_xref)
        pil = Image.open(io.BytesIO(raw["image"]))
        pil.thumbnail((400, 400))
        if pil.mode in ("1", "L", "LA"):
            return "bw_or_gray", 0.0, 0.0
        arr = np.asarray(pil.convert("RGB"), dtype=np.int16)
        sat = arr.max(axis=2) - arr.min(axis=2)
        sat_p95 = float(np.percentile(sat, 95))
        if sat_p95 < 15.0:
            return "bw_or_gray", round(sat_p95, 1), 0.0
        # Fraction of pixels with blue dominance (water / blue grid)
        blue_excess = arr[:, :, 2] - np.maximum(arr[:, :, 0], arr[:, :, 1])
        blue_frac = float((blue_excess > 12).mean())
        return "color", round(sat_p95, 1), round(blue_frac, 4)
    except Exception:
        return "error", 0.0, 0.0


def classify_initial_family(row: dict[str, Any]) -> str:
    fn = row["file"].lower()
    if row["is_geopdf"]:
        return "F1_geopdf"
    if "dore" in fn or "doré" in row["meta"].lower():
        return "F7_hand_sketch"
    if row["pages_with_large_raster"] == 0:
        if row["vector_map_pages"] > 0:
            return "F6_vector_or_non_gridded"
        return "F7_text_only"
    if "goutier" in fn or ("leclair" in fn and row["datum_mentions"] > 0):
        return "F2_layered_toporama"
    if "nunavik" in fn or "koroc" in fn or "ford-river" in fn:
        return "F5_custom_gis_raster"
    if row["datum_mentions"] >= max(2, row["pages_with_large_raster"] // 2) and row["map_page_text_median"] >= 40:
        return "F2_layered_toporama"
    if any(k in fn for k in ("sepaq", "papineau-labelle", "rf-", "cobaric", "parc-national", "tourisrique", "touristique")):
        return "F6_non_gridded_or_circuit"
    if row["sample_color_mode"] == "bw_or_gray":
        # Check if scanned text pages (like Clermont 2002) vs B&W topo map
        if "clermont" in fn and (row["year"] or 2020) <= 2005 and row["text_chars"] == 0:
            return "F7_text_only"
        return "F4_bw_topo_scan"
    if row["sample_color_mode"] == "color":
        return "F3_cropped_color_topo"
    return "needs_visual_triage"


def classify_guide_kind(row: dict[str, Any]) -> str:
    fn = row["file"].lower()
    env = (row["environment"] or "").lower()
    diff = (row["difficulty"] or "").lower()
    map_title = (row["map"] or "").lower()
    if any(k in fn for k in ("acces-en-train", "overview", "presentation", "informations")):
        return "access_or_overview"
    if any(k in fn or k in map_title for k in ("circuit", "boucle", "canot-camping", "papineau-labelle", "sepaq", "pionniers", "parc-national")):
        if "3 -" not in diff and "4 -" not in diff and "5 -" not in diff:
            return "flatwater_or_circuit"
    if (row["length_km"] or 0) >= 120 or any(k in row["watershed"].lower() for k in ("ungava", "james", "labrador", "rupert")):
        return "expedition_river"
    if any(d in diff for d in ("3 -", "4 -", "5 -", "2 -")) or row["rapid_grade_tokens"] >= 3:
        return "whitewater_river"
    if "1 -" in diff or "calme" in env:
        return "flatwater_or_circuit"
    return "whitewater_river"


def assign_wave(row: dict[str, Any]) -> str:
    fam = row["auto_family"]
    kind = row["guide_kind"]
    author = row["author"]
    if fam in ("F7_hand_sketch", "F7_text_only") or kind == "access_or_overview":
        return "wave_6_sketches_text"
    if fam in ("F1_geopdf", "F2_layered_toporama"):
        return "wave_1_layered_geopdf"
    if kind == "flatwater_or_circuit" or fam in ("F6_non_gridded_or_circuit", "F6_vector_or_non_gridded"):
        return "wave_5_circuits_non_gridded"
    if author in ("Charles Leduc", "André Faubert"):
        return "wave_3_leduc_faubert"
    if fam in ("F4_bw_topo_scan", "F5_custom_gis_raster") or author in ("Roger Gagnon", "Lester Kovac", "MRC Maria-Chapdelaine", "Nicolas Boisclair", "Martin Labelle", "Nunavik Parks"):
        return "wave_4_northern_bw_topo"
    return "wave_5_other_whitewater"


def scan_one_pdf(args: tuple[dict[str, str], Path]) -> dict[str, Any]:
    idx_row, allmaps_dir = args
    fn = idx_row["file"]
    pdf_path = allmaps_dir / fn
    slug = fn[:-4] if fn.lower().endswith(".pdf") else fn

    is_geopdf, geopdf_crs = check_geopdf(pdf_path)

    pages = 0
    pages_large_raster = 0
    vector_map_pages = 0
    total_images = 0
    total_text_chars = 0
    ppis: list[float] = []
    max_px = (0, 0)
    map_page_text_lens: list[int] = []
    large_raster_page_indices: list[int] = []
    all_text_parts: list[str] = []

    try:
        doc = pymupdf.open(str(pdf_path))
        pages = len(doc)
        for i, page in enumerate(doc):
            txt = page.get_text("text") or ""
            tlen = len(txt.strip())
            total_text_chars += tlen
            all_text_parts.append(txt)

            pw, ph = page.rect.width, page.rect.height
            page_area = max(1.0, pw * ph)
            imgs = page.get_images(full=True)
            total_images += len(imgs)

            has_large = False
            best_ppi = 0.0
            for im in imgs:
                w, h = im[2], im[3]
                if w * h > max_px[0] * max_px[1]:
                    max_px = (w, h)
                if w >= 600 and h >= 600:
                    has_large = True
                    # Estimate PPI against page size
                    ppi = min(w / (pw / 72.0), h / (ph / 72.0)) if pw > 0 and ph > 0 else 0.0
                    best_ppi = max(best_ppi, ppi)
            if has_large:
                pages_large_raster += 1
                large_raster_page_indices.append(i)
                map_page_text_lens.append(tlen)
                if best_ppi > 0:
                    ppis.append(best_ppi)
            else:
                # Check if rich vector drawing page (non-raster vector map)
                try:
                    drawings = len(page.get_drawings())
                    if drawings > 250:
                        vector_map_pages += 1
                except Exception:
                    pass

        # Sample middle large-raster page for color vs B&W
        sample_color = "none"
        sat_p95 = 0.0
        blue_frac = 0.0
        if large_raster_page_indices:
            mid = large_raster_page_indices[len(large_raster_page_indices) // 2]
            sample_color, sat_p95, blue_frac = sample_image_color_stats(doc, mid)
        doc.close()
    except Exception as exc:
        sample_color = f"err:{type(exc).__name__}"
        sat_p95 = 0.0
        blue_frac = 0.0

    full_text = "\n".join(all_text_parts)
    nts_hits = sorted({re.sub(r"\s+", "", m.upper()) for m in NTS_RE.findall(full_text)})
    utm_hits = sorted({(a + b if a else f"Z{c}").upper() for a, b, c in UTM_ZONE_RE.findall(full_text)})
    scale_hits = sorted({f"1:{m}000" for m in SCALE_RE.findall(full_text)})
    datum_mentions = len(re.findall(r"\b(?:NAD\s*83|NAD\s*27|WGS\s*84|WGS\s*1984)\b", full_text, re.I))
    nad27_mentions = len(re.findall(r"\bNAD\s*27\b", full_text, re.I))
    nad83_mentions = len(re.findall(r"\bNAD\s*83\b", full_text, re.I))
    wgs84_mentions = len(re.findall(r"\bWGS\s*(?:19)?84\b", full_text, re.I))
    rapid_tokens = len(RAPID_TOKEN_RE.findall(full_text))

    author = guess_author(fn, idx_row.get("meta", ""))
    year = guess_year(fn, idx_row.get("meta", ""))
    length_km = parse_length_km(idx_row.get("length", ""))
    med_ppi = round(float(np.median(ppis)), 1) if ppis else 0.0
    med_map_txt = int(np.median(map_page_text_lens)) if map_page_text_lens else 0

    row: dict[str, Any] = {
        "guide_slug": slug,
        "file": fn,
        "watershed": idx_row.get("watershed", ""),
        "river": idx_row.get("river", ""),
        "section": idx_row.get("section", ""),
        "difficulty": idx_row.get("difficulty", ""),
        "environment": idx_row.get("environment", ""),
        "length_raw": idx_row.get("length", ""),
        "length_km": length_km if length_km is not None else "",
        "author": author,
        "year": year if year is not None else "",
        "meta": idx_row.get("meta", ""),
        "map": idx_row.get("map", ""),
        "url": idx_row.get("url", ""),
        "mb": round(pdf_path.stat().st_size / 1e6, 2) if pdf_path.exists() else 0.0,
        "pages": pages,
        "pages_with_large_raster": pages_large_raster,
        "vector_map_pages": vector_map_pages,
        "total_images": total_images,
        "median_raster_ppi": med_ppi,
        "max_raster_px": f"{max_px[0]}x{max_px[1]}" if max_px[0] else "",
        "text_chars": total_text_chars,
        "map_page_text_median": med_map_txt,
        "is_geopdf": is_geopdf,
        "geopdf_crs": geopdf_crs,
        "sample_color_mode": sample_color,
        "sample_sat_p95": sat_p95,
        "sample_blue_frac": blue_frac,
        "datum_mentions": datum_mentions,
        "nad27_mentions": nad27_mentions,
        "nad83_mentions": nad83_mentions,
        "wgs84_mentions": wgs84_mentions,
        "utm_zones": ";".join(utm_hits[:6]),
        "scales": ";".join(scale_hits[:4]),
        "nts_sheets": ";".join(nts_hits[:12]),
        "rapid_grade_tokens": rapid_tokens,
    }
    row["auto_family"] = classify_initial_family(row)
    row["guide_kind"] = classify_guide_kind(row)
    row["wave"] = assign_wave(row)
    return row


def write_summary(rows: list[dict[str, Any]], out_md: Path) -> None:
    total_pages = sum(r["pages"] for r in rows)
    total_rpages = sum(r["pages_with_large_raster"] for r in rows)
    total_km = sum(r["length_km"] for r in rows if isinstance(r["length_km"], (int, float)))
    geopdfs = [r for r in rows if r["is_geopdf"]]
    with_nts = [r for r in rows if r["nts_sheets"]]

    fam_c = collections.Counter(r["auto_family"] for r in rows)
    fam_p = collections.Counter()
    for r in rows:
        fam_p[r["auto_family"]] += r["pages_with_large_raster"]

    wave_c = collections.Counter(r["wave"] for r in rows)
    wave_p = collections.Counter()
    wave_km = collections.Counter()
    for r in rows:
        wave_p[r["wave"]] += r["pages_with_large_raster"]
        if isinstance(r["length_km"], (int, float)):
            wave_km[r["wave"]] += r["length_km"]

    kind_c = collections.Counter(r["guide_kind"] for r in rows)
    auth_c = collections.Counter(r["author"] for r in rows)

    lines = [
        "# Stage 0 Corpus Technical Scan Summary",
        "",
        f"- **Total guides scanned:** {len(rows)}",
        f"- **Total pages:** {total_pages:,} ({total_rpages:,} large-raster map pages)",
        f"- **Parsed river length sum:** {total_km:,.0f} km (across {sum(1 for r in rows if isinstance(r['length_km'], (int, float)))} guides with km listed)",
        f"- **Native GeoPDFs detected via GDAL:** {len(geopdfs)}",
        f"- **Guides with NTS topo sheet IDs in text layer:** {len(with_nts)} ({100.0 * len(with_nts) / max(1, len(rows)):.1f}%)",
        f"- **Guides with explicit datum mention in text:** {sum(1 for r in rows if r['datum_mentions'] > 0)} (NAD83: {sum(1 for r in rows if r['nad83_mentions'] > 0)}, NAD27: {sum(1 for r in rows if r['nad27_mentions'] > 0)}, WGS84: {sum(1 for r in rows if r['wgs84_mentions'] > 0)})",
        "",
        "## Auto-Classified Map Families (Pre-Visual Triage)",
        "",
        "| Family | Guides | Raster Map Pages |",
        "|---|---:|---:|",
    ]
    for fam, cnt in fam_c.most_common():
        lines.append(f"| `{fam}` | {cnt} | {fam_p[fam]} |")

    lines += [
        "",
        "## Guide Categories (Whitewater / Expedition Priority)",
        "",
        "| Guide Kind | Guides |",
        "|---|---:|",
    ]
    for k, cnt in kind_c.most_common():
        lines.append(f"| `{k}` | {cnt} |")

    lines += [
        "",
        "## Wave Assignment Breakdown",
        "",
        "| Wave | Guides | Raster Map Pages | Parsed km |",
        "|---|---:|---:|---:|",
    ]
    for w in sorted(wave_c.keys()):
        lines.append(f"| `{w}` | {wave_c[w]} | {wave_p[w]} | {wave_km[w]:,.0f} |")

    if geopdfs:
        lines += ["", "## Native GeoPDFs Detected", ""]
        for r in geopdfs:
            lines.append(f"- `{r['file']}` ({r['pages']} p, `{r['geopdf_crs']}`, {r['river']})")

    lines += [
        "",
        "## Top Authors",
        "",
        "| Author | Guides |",
        "|---|---:|",
    ]
    for a, cnt in auth_c.most_common(20):
        lines.append(f"| {a} | {cnt} |")

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0 scan of all river-map PDFs.")
    parser.add_argument("--allmaps", type=Path, default=get_allmaps_dir())
    parser.add_argument("--index", type=Path, default=CATALOG_DIR / "index.csv")
    parser.add_argument("--out", type=Path, default=CATALOG_DIR / "corpus_scan.csv")
    parser.add_argument("--summary", type=Path, default=CATALOG_DIR / "corpus_summary.md")
    parser.add_argument("--jobs", type=int, default=min(12, os.cpu_count() or 4))
    args = parser.parse_args()

    with open(args.index, encoding="utf-8") as f:
        idx_rows = list(csv.DictReader(f))

    tasks = [(r, args.allmaps) for r in idx_rows]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(scan_one_pdf, tasks))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(results[0].keys())
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(results)

    write_summary(results, args.summary)
    print(f"Scanned {len(results)} PDFs -> {args.out} and {args.summary}")


if __name__ == "__main__":
    main()
