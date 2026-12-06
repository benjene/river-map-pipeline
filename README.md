# River Map Pipeline (`river-map-pipeline`)

An open, iterative, multi-agent + GIS + LiDAR + ML pipeline for turning PDF river paddling guides (~389 Quebec & Canadian rivers from [Cartes Plein Air](https://cartespleinair.org/)) into georeferenced maps and visually verified GIS vector datasets:

- **Confirmed river route / channel lines** (`channel`), with **explicit documented gaps (`route_gaps`)** wherever the route or alternate paths are genuinely unclear—never guessing certainty.
- **Exhaustive rapid & fall lines** (`rapids`) cut from the channel—plus every visible rapid/fall on alternate island arms, side channels, and inside route gaps.
- **Portages, campsites, access points, km markers, hazards & POIs** (`portages`, `camps`, `access_points`, `km_markers`, `pois`) linked with full source provenance (`author`, `year`, `survey_flow`, `source_url`).

## Core Design Principles

1. **Never fabricate route certainty.** Where an island split, braided reach, unmarked lake, or cloud gap leaves the route ambiguous, leave a hole in `channel` logged in `route_gaps`—and still mark **every** rapid and feature visible on any arm.
2. **Multi-witness geometry.** Combine the georeferenced guide page, public vector hydrography (**GRHQ / NHN**), high-resolution satellite imagery (**ESRI / MFFP orthos**), and high-resolution elevation (**Quebec 1 m LiDAR MNT / 2 m ArcticDEM**) so drops and channels are verified even on silty, dark-green, or tree-canopied rivers.
3. **Deterministic GIS + Orchestrated Vision Subagents + Colab ML Flywheel.** Deterministic code handles exact transforms, water matching, shortest-path routing, and automated invariants; parallel vision agents handle triage, burned-in map reading, and **blind visual QA**; verified outputs train specialized Colab GPU segmentation & symbol-detection models that improve every subsequent wave.
4. **Iterate and measure every run.** Progress is executed in structured waves prioritizing whitewater & expedition rivers first, tracked quantitatively in [docs/wave_scorecards.csv](docs/wave_scorecards.csv) and [docs/retrospectives/](docs/retrospectives/).

## Documentation

| Document | What It Covers |
|---|---|
| [docs/METHODOLOGY.md](docs/METHODOLOGY.md) | Master 6-stage pipeline, multi-agent topology, wave schedule, and data schemas |
| [docs/GEOREF_GUIDE.md](docs/GEOREF_GUIDE.md) | Georeferencing all 7 map families (GeoPDF, Toporama, cropped blue-grid topos, B&W photocopies, GIS rasters, gridless maps, 1D sketches) |
| [docs/RAPID_PLACEMENT.md](docs/RAPID_PLACEMENT.md) | Channel tracing, ambiguity gaps, LiDAR/whitewater rapid snapping, and lessons from the Moisie pilot |
| [docs/QA_PROTOCOL.md](docs/QA_PROTOCOL.md) | 3-layer validation gates, blind visual QA protocol, override formats, and quality tiers A–D |
| [docs/ML_FLYWHEEL.md](docs/ML_FLYWHEEL.md) | Active-learning Colab GPU models (Water/Whitewater/Sandbar Segmenter, Symbol Detector, 1D Rapid Drop Detector) & promotion gates |
| [docs/wave_scorecards.csv](docs/wave_scorecards.csv) | Quantitative metrics across every wave |
| [prompts/](prompts/) | Versioned system/task prompt templates for all subagent roles |

## Repository Layout

```text
river-map-pipeline/
├── docs/                # Living methodology, guides, QA protocol, scorecards & retrospectives
├── prompts/             # Versioned subagent prompt templates (triage, georef, extraction, blind QA, retro)
├── src/rivermaps/       # Generalized Python GIS/CV/hydrology package
├── workflows/           # Parallel multi-agent workflow orchestration scripts
├── notebooks/           # Google Colab GPU training & benchmark notebooks
├── tests/               # Unit & regression tests (anchored by the frozen Moisie benchmark)
├── catalog/             # Master 389-guide index, technical corpus scan & triage manifest
├── guides/<slug>/       # Per-guide lightweight metadata, transforms, overrides, GeoJSON outputs & QA reports
└── rivers/<river>/      # Multi-guide merged rivers & cross-edition observations
```

Heavy binaries (source PDFs, warped GeoTIFFs, satellite/LiDAR caches, ML weights, and review PNGs) live outside Git in a local cache directory configured via `RIVERMAPS_CACHE_DIR` / `ALLMAPS_DIR`.

## Setup

```bash
# 1. Install Canadian NAD27 NTv2 grid (required for accurate NAD27 -> NAD83 transforms)
projsync --file ca_nrc_ntv2_0.tif

# 2. Create environment
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -e ".[dev]"

# 3. Point to your local PDF & cache folders
export ALLMAPS_DIR=/path/to/AllMaps
export RIVERMAPS_CACHE_DIR=/path/to/river-map-cache

# 4. Run corpus scan & tests
.venv/bin/rivermaps-scan --allmaps "$ALLMAPS_DIR" --index catalog/index.csv --out catalog/corpus_scan.csv
.venv/bin/pytest
```
