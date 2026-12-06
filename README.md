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

## Live Progress Snapshot (Waves 0–2 Pilot)

- **Corpus cataloged & scanned:** **389 guides** (`386` unique PDFs, `3,531` pages, `18,331` km) in [catalog/corpus_summary.md](catalog/corpus_summary.md); **23** Wave 1–2 guides visually triaged (`guides/<slug>/manifest.json`).
- **Stage 1 zero-click georeferencing:** **111 / 113 sheets (98.2%)** locked automatically across **14 rivers & 6 cartographer families** (`Goutier`, `Leduc`, `Faubert`, `Boisclair`, `Gagnon`, `Stéphane Labelle`), handling black/blue/grey/red grids, all 4 rotations, cross-zone UTM (`Z17–Z20`), and mixed `NAD27/NAD83` PDFs (`1.0–4.2 m` RMS, `~4.8 m` median overlap).
- **Unified multi-river GeoJSON outputs ([rivers/](rivers/)):** **9 rivers (`698.2 km`)**, **13** documented ambiguity `route_gaps`, **353** rapid lines (100% of new rivers profiled with live **1 m HRDEM LiDAR**), **143** camps, **17** portages, **47** access points, **197** POIs.

| River | Cartographer Family | Mapped km | Confirmed Segs / Gaps | Rapids (1 m LiDAR) | Camps / POIs | Status |
|---|---|---:|---:|---:|---:|---|
| [moisie](rivers/moisie/) | Goutier (Gold Benchmark #1) | 355.7 | 1 / 0 | 127 | 46 / 113 | Tier A (Gold Baseline) |
| [bonaventure](rivers/bonaventure/) | Goutier (Wave 1) | 124.7 | 9 / 9 | 124 (100%) | 36 / 39 | Tier A (`2` blind QA rounds, v4 LiDAR HAND) |
| [noire-roxton-falls](rivers/noire-roxton-falls/) | Charles Leduc (Wave 2) | 16.3 | 4 / 3 | 17 (100%) | 0 / 3 | Tier A (`2` blind QA rounds, `0` fails/`0` warns) |
| [beaurivage](rivers/beaurivage/) | André Faubert (Wave 2) | 10.1 | 1 / 0 | 19 (100%) | 0 / 7 | Tier A (`3` blind QA rounds, `0` fails/`0` warns) |
| [saint-maurice](rivers/saint-maurice/) | Stéphane Labelle (mixed NAD27/83) | 14.4 | 2 / 1 | 3 (100%) | 0 / 3 | Tier B (`1` blind QA round, `0` fails/`0` warns) |
| [assemetquagan](rivers/assemetquagan/) | André Faubert (NAD27 canyon) | 31.6 | 1 / 0 | 11 (100%) | 0 / 4 | Rebuilt on v4 LiDAR HAND (pending R2 QA) |
| [desert](rivers/desert/) | Charles Leduc (multi-river Aigle-Désert) | 88.3 | 1 / 0 | 31 (100%) | 56 / 18 | Stages 1–4 built (pending R1 QA) |
| [tomifobia](rivers/tomifobia/) | Nicolas Boisclair (Wave 2) | 41.7 | 1 / 0 | 18 (100%) | 3 / 7 | Stages 1–4 built (pending R1 QA) |
| [joseph](rivers/joseph/) | Stéphane Labelle (red NAD27) | 15.5 | 1 / 0 | 3 (100%) | 2 / 3 | Stages 1–4 built (pending R1 QA) |

See [docs/retrospectives/wave_01_live_notes.md](docs/retrospectives/wave_01_live_notes.md) for all **19 empirical failure modes & pipeline upgrades** shipped during Waves 0–2.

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

# 4. Run corpus scan, tests, or end-to-end guide pipeline
.venv/bin/rivermaps scan
.venv/bin/pytest -v
.venv/bin/rivermaps georef <guide_slug>
.venv/bin/rivermaps trace <guide_slug>
.venv/bin/rivermaps place <guide_slug>
.venv/bin/rivermaps check <guide_slug>
.venv/bin/rivermaps qgis <guide_slug>
.venv/bin/rivermaps merge
```
