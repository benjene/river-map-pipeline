# Master Methodology: Scaling River Paddling Guides to Verified GIS Data

This document defines the end-to-end engineering, multi-agent, QA, and machine-learning methodology used by `river-map-pipeline` to turn the ~389 Quebec & Canadian river paddling guides from [Cartes Plein Air](https://cartespleinair.org/) into georeferenced maps and visually verified vector GIS layers.

---

## 1. Core Principles

1. **Never fabricate route certainty (the Ambiguity Gap Rule).**
   Wherever the paddled route is genuinely unclear or splits into alternate channels without evidence of which arm paddlers take (e.g., an unlabelled island split, braided delta, unmarked wide lake crossing, or unreadable cloud gap), **do NOT force a guessed route line**. Leave an explicit gap ("hole") in the confirmed `channel` segments and record the gap's location and reason in `route_gaps`.
2. **Mark every rapid and feature exhaustively.**
   Even inside a route gap—and on **all** alternate island arms, side channels, unrated drops, and portage alternatives—mark every rapid, fall, ledge, campsite, portage, access point, hazard, and POI visible on the guide or confirmed on imagery/elevation.
3. **Never trust a single source alone.**
   - *Guide pages* tell you which route, which rapid/grade/length, and historical paddling notes—not exact bank/water geometry (base maps are 10–30 m off in narrow reaches, marks are 30–110 m loose along the river).
   - *Satellite imagery* shows where water, whitewater, sandbars, and islands are—not which feature is which, and fails under cloud, canyon shadow, dark green ruffled water, or dense tree canopy.
   - *Elevation (Quebec 1 m LiDAR MNT / 2 m ArcticDEM)* shows water-surface slope drops directly—catching rapids on silty, dark-green, and canopied rivers where whitewater is invisible.
   - *Public vector hydrography (GRHQ / NHN)* anchors georeferencing and narrow-creek connectivity—but can be outdated on shifting sandbar meanders.
4. **Deterministic math + Vision Subagents + Trained CV Models.**
   Use deterministic code for exact geometry, transforms, routing, and invariant checking; orchestrated parallel vision subagents for map triage, burned-in label reading, and **blind visual QA**; and Colab-trained ML models (exported to ONNX) to absorb hard visual failure modes across waves.
5. **Measure, learn, and improve after every wave.**
   Every wave prioritizes whitewater & expedition rivers first, logs quantitative accuracy & override rates in [wave_scorecards.csv](wave_scorecards.csv), mines overrides into pipeline fixes and ML training labels, and promotes new models only if they beat the previous version on a frozen held-out benchmark.

---

## 2. Corpus Taxonomy (7 Map Families)

Every PDF in `catalog/index.csv` (389 catalog rows / 386 unique PDFs after MD5 deduplication, 3,531 pages, ~336 unique rivers, ~18,331+ mapped km across 12 watersheds) falls into one of seven cartographic families:

| ID | Family | Examples | Georeferencing Method | Annotation Extraction Method |
|---|---|---|---|---|
| **F1** | Native GeoPDF | Esri ArcMap / QGIS exports (Papineau-Labelle 2014) | Direct GDAL/GeoPDF transform read | PDF vector + text layer + vision verification |
| **F2** | Layered Toporama Prints | Goutier (13 guides), Leclair | Clean base image + black 1 km UTM grid fit | Generalized PDF/SVG vector + text-bbox parser |
| **F3** | Cropped Colour Topo Scans | Leduc (~91), Faubert (~63), Clermont (recent), Boisclair (~10), Rousseau | Colour blue-grid + Radon tilt detector + integer-km GRHQ water match (NAD27/NAD83 auto) | Symbol detector (Wave 2+) + tiled Neon XHigh vision agents + narrative text cross-check |
| **F4** | B&W Topo Photocopies / Prints | Gagnon (~25), Kovac (~9), MRC (9), Hudon | Neutral black-grid + Radon tilt + seam check + boxed UTM label / GRHQ match | Symbol detector + tiled Neon XHigh vision agents + narrative cross-check |
| **F5** | Custom GIS Raster Maps | Nunavik Parks (Ford 2019, Koroc 2013) | Arbitrary-spacing grid / frame tick fit (e.g. 500 m) | Tiled Neon XHigh vision agents (handles shaded rapid polygons) |
| **F6** | Non-Gridded Scale Maps | SEPAQ, COBARIC, park brochures | Named-lake/confluence GCPs (CGNDB/GRHQ) + shoreline affine refinement | Tiled Neon XHigh vision agents |
| **F7** | Hand Sketches & Text-Only | Guy Doré (1983/1985), Clermont 2002, Saucier 2019 | **No raster warp** (`linear_1d`); anchor named lakes/km onto real GRHQ+sat channel | Vision/OCR extraction anchored along real river stationing + LiDAR/whitewater refinement |

---

## 3. End-to-End 6-Stage Pipeline

```mermaid
flowchart TD
    S0["Stage 0: Triage & Intake<br/>(GeoPDF scan + NTS/Datum parse + Triage Agents)"]
    S1["Stage 1: Multi-Method Georeferencing<br/>(F1 GeoPDF / F2-F5 Grid+GRHQ / F6 GCP / F7 1D)"]
    S2["Stage 2: Annotation Extraction<br/>(PDF/SVG OR Symbol Detector + Vision Agents)"]
    S3["Stage 3: Channel Tracing + Ambiguity Gaps<br/>(Guide + GRHQ/NHN + Sat + LiDAR + ML Water)"]
    S4["Stage 4: Rapid & POI Placement<br/>(Main, Alternate-Arm & In-Gap Features)"]
    S5["Stage 5: Blind Visual QA, Freeze & River Merge"]
    L["Post-Wave Retrospective + Colab ML Retrain"]

    S0 --> S1 --> S2 --> S3 --> S4 --> S5 --> L
    L -.->|Code, prompt & ONNX model upgrades| S2
    L -.->|Code, prompt & ONNX model upgrades| S3
    L -.->|Code, prompt & ONNX model upgrades| S4
```

### Stage 0 — Intake, Reference Stack & Triage
- **Automated technical scan (`rivermaps.catalog`):** Scans all PDFs with `gdalinfo` (native GeoPDF detection), `pymupdf` (per-page image counts, DPI, vector path counts, text blocks, NTS sheet regexes like `22B/02` / `23B15`, datum keywords, rapid-grade tokens, author extraction, whitewater priority score).
- **Parallel Triage Agents (`prompts/triage_agent.md`):** Inspect page thumbnails + intro/legend pages to produce each guide's `manifest.json`: family (`F1`–`F7`), exact page roles (`cover`, `narrative`, `legend`, `access_map`, `river_sheet`, `inset`), legend dictionary, survey date & observed river flow/gauge level, and priority tier.
- **Tiered External Geospatial Cache (`RIVERMAPS_CACHE_DIR`):**
  1. *Hydrography:* Quebec **GRHQ** (primary in QC) → Federal **NHN / CanVec** (ON, NB, Labrador, Nunavik fallback).
  2. *Elevation:* Quebec **1 m LiDAR MNT** / Federal **HRDEM** (south of ~52° N) → **ArcticDEM 2 m** (north of ~52° N) → **CDEM 20 m** fallback.
  3. *Imagery:* **ESRI World Imagery (z16)** primary + **Quebec MFFP Orthophotos / ESRI Wayback** fallback for cloudy windows.
  4. *Toponymy:* Quebec *Commission de toponymie* + Federal *CGNDB* gazetteer for resolving named lakes/rivers/bridges to UTM coordinates & zones.

### Stage 1 — Georeferencing
See [GEOREF_GUIDE.md](GEOREF_GUIDE.md) for exact algorithms, datum handling (`ca_nrc_ntv2_0.tif`), integer-km GRHQ registration, paste-seam splitting, and checks.

### Stage 2 — Unified Annotation Extraction
All extraction paths output the canonical `annotations.json` per guide:
- `rapids` (id, sheet, raw_label, grade, length_m, leader_pts_utm, hatch_pts_utm, bank_notes, narrative_ref)
- `km_markers` (km, direction_hint, pt_utm)
- `camps` (code, capacity, quality, pt_utm, notes)
- `portages` (length_m, bank, start_utm, end_utm, trail_pts_utm, notes)
- `access_points` (kind, name, pt_utm, road_notes)
- `pois_hazards` (kind, label, pt_utm, notes)
- `route_arrows` (pts_utm, direction_deg)
- `guide_meta` (author, year, survey_date, observed_flow, source_url)

### Stage 3 — River Channel Tracing & Explicit Ambiguity Gaps
See [RAPID_PLACEMENT.md](RAPID_PLACEMENT.md). Key outputs:
- `channel`: Ordered confirmed `LineString` segments (`segment_id`, `seq_order`, `branch_id`, `geom_source`, `length_m`).
- `route_gaps`: Explicit polygon/connector records for every gap (`gap_id`, `after_segment_id`, `before_segment_id`, `reason`, `note`).

### Stage 4 — Rapid Lines & Feature Placement
See [RAPID_PLACEMENT.md](RAPID_PLACEMENT.md). Every rapid receives:
- `channel_relation`: `main_route` | `alternate_arm` | `in_route_gap` | `side_channel`
- Multi-witness placement combining guide marks + satellite whitewater + LiDAR/ArcticDEM slope drop.
- Frozen reviewed geometries stored in `overrides/checked.gpkg` with drift monitoring.

### Stage 5 — Blind Visual QA, Freeze & River Merging
See [QA_PROTOCOL.md](QA_PROTOCOL.md).
- Per-guide outputs live in `guides/<guide_slug>/outputs/` (WGS84 GeoJSON) + local `.gpkg` / QGIS review project.
- Multi-guide rivers (38 rivers covering 91 guides) are aggregated in `rivers/<river_slug>/`, stitching adjacent sections and preserving multi-edition rapid observations with full per-guide attribution.

---

## 4. Multi-Agent Workflow Topology

Every wave runs via Python workflow orchestration scripts (`workflows/`) fanning out parallel Neon XHigh agents with strict JSON output schemas:

1. **Triage Agents (`prompts/triage_agent.md`)** — Classify PDFs, page roles, legends, NTS sheets, flow metadata.
2. **Georef Reader & Verifier Agents (`prompts/georef_agent.md`)** — Read grid labels/North arrows, supply named-lake GCPs for gridless maps, visually verify sheet-over-satellite overlays.
3. **Burned-In Map Extractor Agents (`prompts/map_extractor_agent.md`)** — Read overlapping UTM-gridded map crops (+ ML symbol detector proposals in Wave 2+) and reconcile against narrative text pages.
4. **Blind Visual QA Reviewers (`prompts/qa_channel_reviewer.md`, `prompts/qa_rapid_reviewer.md`)** — **Fresh context only**; inspect 1.5 km channel strips and 3-panel + elevation-strip rapid cards; emit exact UTM `channel_via`, `insert_gap`, `from`/`to`, or `open` records.
5. **Post-Wave Retrospective Agent (`prompts/retrospective_agent.md`)** — Mines all overrides & QA findings after each wave, proposes pipeline/prompt upgrades, builds hard-example ML manifests, and appends [wave_scorecards.csv](wave_scorecards.csv).

---

## 5. Wave Execution Schedule (Whitewater & Expedition Rivers First)

| Wave | Priority Scope | Target Guides | Key Milestone |
|---|---|---:|---|
| **Wave 0** | Foundation, NAD27 NTv2 grid, Moisie Gold #1 migration, full 389-guide scan & triage | 389 triaged; 1 Gold | Complete `catalog/corpus_scan.csv` & `triage_manifest.json`; repo live |
| **Wave 1** | Layered Toporama whitewater/expedition guides (Goutier, Leclair) + Native GeoPDFs | ~20 guides | Generalized multi-river pipeline + PDF/SVG extractor + LiDAR drop signal + blind QA loop |
| **Wave 2** | Cross-family whitewater pilot (5 Leduc, 4 Faubert, 2 Gagnon, 2 Kovac, 1 Clermont, 1 Nunavik) | ~15 guides | Blue/skewed grid finder, integer-km GRHQ match, NAD27 auto, ArcticDEM, burned-in VLM extraction |
| **ML Cycle 1** | Colab GPU training on Moisie + Wave 1–2 verified truth (~2,500+ km, ~400 sheets) | Models v1 | Promote ONNX **M1 (Water/Whitewater/Sandbar)** & **M2 (Map Symbols)** if beating held-out baseline |
| **Wave 3** | Bulk Leduc + Faubert whitewater & expedition guides | ~145 guides | High-throughput parallel workflow batches using M1 v1 + M2 v1 |
| **ML Cycle 2** | Hard-example retrain on Wave 3 overrides + train **M3 (1D LiDAR+Whitewater Rapid Detector)** | Models v2 | Cut channel & rapid override rates by >50% |
| **Wave 4** | Bulk Northern & B&W whitewater/expedition guides (Gagnon, Kovac, MRC, Boisclair, Labelle, Hudon, Nunavik) | ~65 guides | Full ArcticDEM + NAD27 + B&W photocopy coverage |
| **Wave 5** | Remaining single-author whitewater rivers, then non-gridded park/SEPAQ maps & canoe circuits | ~110 guides | Complete all cartographic maps + multi-branch circuit graphs |
| **Wave 6** | Hand sketches (Doré), text-only river logs (Clermont 2002, Saucier), & 38 multi-guide river merges | ~35 guides + merges | Master Quebec/Canada river atlas + v1.0 release |

---

## 6. Canonical Output Schema (`guides/<guide_slug>/outputs/`)

All committed vector layers are **WGS84 (`EPSG:4326`) GeoJSON** (working computations run in the river's native NAD83 UTM zone, `EPSG:26917`–`26921`):

| File | Geometry | Key Properties |
|---|---|---|
| `channel.geojson` | `LineString` (ordered confirmed segments) | `guide_slug`, `segment_id`, `seq_order`, `branch_id`, `start_km`, `end_km`, `length_m`, `geom_source`, `qa_status` |
| `route_gaps.geojson` | `LineString` or `Polygon` | `guide_slug`, `gap_id`, `after_segment_id`, `before_segment_id`, `reason`, `approx_length_m`, `note` |
| `rapids.geojson` | `LineString` | `id`, `guide_slug`, `sheet`, `name`, `grade`, `grade_raw`, `labelled_length_m`, `geom_length_m`, `dist_km`, `channel_relation`, `geom_source`, `whitewater_share`, `lidar_drop_m`, `lidar_slope_m_km`, `notes`, `flags`, `qa_status` |
| `portages.geojson` | `LineString` (or `Point` if trail undrawn) | `id`, `guide_slug`, `sheet`, `length_m`, `bank`, `dist_km`, `notes`, `qa_status` |
| `camps.geojson` | `Point` | `id`, `guide_slug`, `sheet`, `code`, `capacity`, `quality`, `river_side`, `dist_km`, `notes`, `qa_status` |
| `access_points.geojson` | `Point` | `id`, `guide_slug`, `sheet`, `kind`, `name`, `dist_km`, `notes` |
| `km_markers.geojson` | `Point` | `km`, `guide_slug`, `sheet`, `dist_km`, `offset_from_channel_m` |
| `pois.geojson` | `Point` | `id`, `guide_slug`, `sheet`, `kind`, `label`, `river_side`, `dist_km`, `notes` |
| `sheets.geojson` | `Polygon` | `sheet`, `guide_slug`, `crs_epsg`, `datum`, `rms_m`, `grhq_match_score`, `georef_method` |
