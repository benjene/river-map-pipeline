# Georeferencing River Map Guides: Generalized Method (All 7 Map Families)

Built from the 34-sheet Moisie pilot (Goutier 2023) and expanded for all 389 guides in `AllMaps/`. This guide covers getting every map page accurately onto the ground before annotation extraction and channel tracing.

---

## 1. Ten Non-Negotiable Rules (Hard-Won from the Moisie Pilot)

1. **Classify the map family before touching a pixel.** One author's guides nearly always share one map style, grid colour, datum, and layout.
2. **If the page has a printed UTM grid, use the grid.** It locks scale, rotation, tilt, and sub-kilometre phase to ~0.3 px (~2–4 m) with zero manual clicking.
3. **Lines are the measurement; labels (or water-mask correlation) are only the integer numbering.**
4. **A wrong integer-km label moves the sheet by 1,000 m while leaving crossing RMS perfect.** Fit residuals prove line regularity, *not* ground truth. An independent ground witness (GRHQ/Toporama water match + sheet overlaps) is mandatory.
5. **Always check NAD27 vs. NAD83.** A NAD27 grid read as NAD83 is ~220 m too far south and ~40–50 m off in easting. Always ensure `ca_nrc_ntv2_0.tif` is installed (`projsync --file ca_nrc_ntv2_0.tif`) so PROJ/GDAL apply the true NTv2 shift instead of a silent ballpark fallback.
6. **Never assume across sheets.** A single guide can contain 0°, 90°, 180°, and 270° rotations, scale changes, paste seams, and two UTM zones (e.g., zone 19 and zone 20 on the Moisie).
7. **Keep the exact transform from PDF page points (`pt2utm`) as well as image pixels (`px2utm`) — and ALWAYS apply the PDF image placement CTM (`pdf_image.py`).** Some PDFs (e.g. Goutier Bonaventure) store embedded base rasters vertically mirrored inside the PDF stream and flip them upright via a negative-Y PDF matrix (`td < 0`); LibreOffice/OpenOffice PDFs (Leduc, Faubert, Gagnon) wrap images inside Form XObjects. Always extract via `page.get_image_info(xrefs=True)` and orient the bitmap to page-reading orientation before grid detection or water matching!
8. **Extract the clean embedded raster when available; do not rasterize layered pages unnecessarily.** On Goutier/layered PDFs, the clean base raster has zero labels occluding the grid.
9. **Stop refining georeferencing around 5–10 m.** Base maps are 10–30 m off the real river in narrow reaches and guide marks are 30–110 m loose along the river. Spend precision budget on satellite + LiDAR channel/rapid placement, not chasing 0.5 m paper distortion.
10. **Always visually inspect over satellite + GRHQ shorelines before calling a sheet done.**

---

## 2. Coordinate & File Conventions

For each georeferenced sheet, store lightweight metadata in `guides/<slug>/georef/sheetNN.json` (committed to Git) and warp `sheetNN.tif` into `RIVERMAPS_CACHE_DIR/georef/<slug>/` (4 m north-up JPEG-in-TIFF with internal cutline mask, *not* committed):

- **Affine convention:** 6 numbers `[a, b, c, d, e, f]` where `E = a*x + c*y + e` and `N = b*x + d*y + f`.
- **Pixel origin (GDAL convention):** `(0.0, 0.0)` is the top-left corner of pixel `(0, 0)`; center of pixel `(col, row)` is `(col + 0.5, row + 0.5)`.
- **Page points:** Origin at top-left of page, y downward (matching `pymupdf` / `pdftocairo -svg`).
- **Working CRS:** Native NAD83 UTM zone (`EPSG:26917`–`26921`). Sheets gridded in NAD27 (`EPSG:26717`–`26721`) fit in their native NAD27 UTM coordinates first, then transform cleanly to NAD83 UTM via NTv2 (`ca_nrc_ntv2_0.tif`).

| UTM Zone | Longitude Band | Central Meridian | NAD83 EPSG | NAD27 EPSG |
|---|---|---|---|---|
| 17 | 84°–78° W | 81° W | `EPSG:26917` | `EPSG:26717` |
| 18 | 78°–72° W | 75° W | `EPSG:26918` | `EPSG:26718` |
| 19 | 72°–66° W | 69° W | `EPSG:26919` | `EPSG:26719` |
| 20 | 66°–60° W | 63° W | `EPSG:26920` | `EPSG:26720` |
| 21 | 60°–54° W | 57° W | `EPSG:26921` | `EPSG:26721` |

---

## 3. Georeferencing Methods by Map Family

### Family F1 — Native GeoPDF
- Check every PDF at Stage 0 with `gdalinfo`.
- If a valid GeoPDF coordinate system & geotransform exist (e.g. Esri ArcMap / QGIS exports), export directly to `sheetNN.json` and run the standard GRHQ water-match & visual overlay check.

### Families F2–F5 — Gridded Maps (Toporama, Cropped Colour Scans, B&W Photocopies, GIS Rasters)

This unified pipeline handles **~80%+ of all map pages** across the entire corpus:

#### Step 1: Generalized Grid-Line & Tilt Detection (`src/rivermaps/georef/grid_detector.py`)
1. **Channel Scoring (by map family — `grid_detector.py`):**
   - *Neutral black grid (`F2`, `F4` — Goutier, Gagnon, Kovac, MRC):* Continuous neutral darkness (`max(0, 215 - lum) * exp(-sat/35)`), never a hard binary threshold (JPEG ringing smears thin lines to luminance 90–110).
   - *Pale blue grid (`F3` — Leduc, Faubert, Clermont, Boisclair, Rousseau):* High-pass blue chroma (`B - 0.55*R - 0.45*G` minus 15×15 local blur) so broad pale-blue lake fills do not drown out thin 1–3 px grid lines.
   - *Faint grey / dotted grid (`F5` — Nunavik Parks Ford/Koroc):* High-pass neutral luminance filter.
   - *Red grid (discovered in Wave 1 triage on Stéphane Labelle's Saint-Maurice NAD27 sheets):* High-pass red chroma (`R - 0.55*G - 0.45*B` minus local blur).
   - *Empirical Wave 0 benchmark:* 10/10 diverse test sheets passed on first run (`auto` mode) with 0.05–0.90 px RMS across all 5 grid styles and tilts up to ±1.8°.
2. **Tilt Estimation via Radon / Projection Variance:**
   - Sweep angles $\theta \in [-10^\circ, +10^\circ]$ (coarse 0.25°, refined to 0.02°) maximizing the sharp-peak energy of row/column median projections. This solves skewed paper scans that broke Moisie's ~1° band limit.
3. **Auto-Spacing & Sub-Pixel Band Fitting:**
   - Do **not** hardcode 1:50,000! Find the fundamental grid period $s$ directly from the autocorrelation of the de-rotated projection peaks (automatically handling 1:50k, 1:32k, 1:20k, and Ford's 500 m grid).
   - Divide the image into 12 bands along each axis; measure centroid peaks per band; fit a straight line per grid index; keep lines within 2.0 px of the regular lattice.
   - **Frame isolation:** Pick the heaviest outermost line within 15 px of the map border; drop grid lines within 8 px of the frame from the least-squares fit (they keep their index but the frame biases their centroid).
4. **Paste-Seam Detection (`F4` B&W photocopies):**
   - If lattice residuals show a step jump (> 2 px) between the left/right or top/bottom halves of a page (two photocopied topo halves taped together), split along the seam and fit two independent half-sheet affines (`sheetNN_a`, `sheetNN_b`).

#### Step 2: Automated Integer-km Numbering via GRHQ / NHN Water Matching (`water_match.py`)
Most Leduc and Faubert sheets have **cropped margins with zero printed grid numbers** (and Clermont has only 2-digit numbers). Because Step 1 already solved scale, tilt, and sub-km phase $(x_0, y_0)$ to ~0.3 px:
1. **Search Bounding Box:** Derived automatically from `catalog/index.csv` (`watershed`, `river`, `section`) + NTS sheet IDs parsed from intro pages (e.g. `22/B/02`, `22/B/07`) + any named lakes/rivers resolved via the Quebec *Commission de toponymie* / CGNDB gazetteer.
2. **Candidate Hypothesis Space:**
   - Discrete integer-km shifts $(\Delta E_{\text{km}}, \Delta N_{\text{km}})$ inside the river search box (typically 20×20 to 50×50 km = 400–2,500 integer candidates, evaluated in < 1 s via FFT phase correlation!).
   - Cardinal rotation $\in \{0^\circ, 90^\circ, 180^\circ, 270^\circ\}$ (narrowed to 1 when the North arrow or upside-down topo text is read by the Georef Agent).
   - Datum $\in \{\text{NAD83}, \text{NAD27}\}$ (unless explicitly locked by header text; testing both catches unmarked NAD27 paper sheets automatically because the ~220 m north shift drops correlation dramatically!).
3. **Water / Shoreline Representation:**
   - *Colour topos (`F2`, `F3`, `F5`):* Sample water fill chroma (`B > G` and blue excess above paper white, tuned per sheet rather than hardcoded `B - R > 28`) + river/lake shoreline edges matched against rasterized **GRHQ / NHN vector water polygons & lines** (zero Toporama symbology mismatch!).
   - *B&W photocopies (`F4`):* Match dark lake/river shorelines and flat shaded water textures against GRHQ shorelines, **always paired with** the Georef Agent reading boxed UTM coordinates (e.g. `5 66 000 / 63 08 000` on Gagnon, `390050 / 6274220` on Kovac — note Kovac's labels are NAD27 lines relabelled with WGS84 coordinates, so use them directly as WGS84/NAD83!).
4. **Redundancy Cross-Check & Flooded-Reservoir Guard:** Whenever at least 2 grid labels per axis are printed on the page, the Georef Agent reads them (enforcing exact 1,000 m/line spacing, watching `99 -> 00` rollovers) and confirms exact agreement with the water-matched integer km. **Watch out for Hydro-Québec reservoirs flooded after the vintage 1970s–80s paper NTS edition** (e.g., Lac Sainte-Anne on Roger Gagnon's *Godbout-Est* sheets 1–2, flooded in 2005): the modern Toporama shoreline diverges sharply from the pre-dam paper shoreline, dropping `water_margin` below `0.05`. Whenever `water_margin < 0.05`, treat the sheet as unconfirmed and anchor its integer km via `georef_agent.md` Mode A (reading printed/boxed UTM coordinates or anchoring via adjacent non-flooded sheets).

#### Step 3: Affine Fit & GeoTIFF Warp
- Fit a 6-parameter affine through all valid grid intersections (typically 80–150 crossings; never a high-order polynomial that bends to noise).
- Warp north-up to 4 m pixels clipped cleanly to the frame polygon.

### Family F6 — Designed Non-Gridded Scale Maps (SEPAQ, COBARIC, Park Brochures)
1. **Georef Agent** reads the map's named lakes, outlets, confluences, islands, and road bridges (6–12 well-distributed points across the sheet).
2. Resolve each landmark against GRHQ/CGNDB waterbody geometry (exact lake outlet / island tip / confluence coordinates).
3. Fit a **RANSAC similarity or affine transform** (rejecting outlier points, never polynomial unless clearly schematic).
4. Refine translation/scale/rotation locally by maximizing shoreline IoU against GRHQ water polygons. Target accuracy: ≤ 25 m (more than sufficient since satellite + LiDAR refine the actual channel and rapids).

### Family F7 — Hand Sketches & Text-Only Guides (Doré, Clermont 2002, Saucier)
- **Do NOT warp the raster.** Set `georef_method = "linear_1d"`.
- Trace the real river channel first from GRHQ/NHN + satellite + LiDAR.
- Anchor the guide's named lakes, tributaries, bridges, and km markers to exact channel stationing (`dist_km`), creating a piecewise-linear mapping `guide_km -> real_channel_km` so every rapid and feature is placed along the real river and refined by whitewater + LiDAR slope drops.

---

## 4. Mandatory Georeferencing Verification Gate

Every georeferenced sheet must pass **all four** independent checks (logged in `guides/<slug>/georef/checks.csv`):

| Failure Mode | Check | Pass Criterion |
|---|---|---|
| Bad line fit / undetected paste seam | Crossing affine RMS & max residual | RMS < 10 m, max < 20 m (split sheet if seam found) |
| Off-by-1 km misread or wrong rotation | Sheet-to-sheet overlap correlation (**with grid lines masked out!**) | Median offset < 25 m across overlapping pairs |
| Wrong datum (NAD27/NAD83), zone, or 1 km shift | Sheet water vs. GRHQ/NHN vector water correlation + peak-to-2nd-peak ratio | Offset < 25 m (no ~220 m N datum spike!), clear unique peak; big-water/open-lake sheets require an overlap or visual anchor witness |
| Page-to-image transform drift (layered PDFs) | Rendered PDF page vs. placed base image correlation | ≤ 0.5 pt (~9 m) |
| Anything subtle (pasted inset screenshot, skewed edge, wrong island) | **Neon XHigh Georef Verifier Agent** inspecting sheet at 50% opacity over satellite + bright cyan GRHQ shorelines | Visual sign-off or flag for re-fit |
