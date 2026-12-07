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

## Live Progress Snapshot (Waves 0–2 Pilot — Post-Audit `v5`)

- **Corpus cataloged & scanned:** **389 guides** (`386` unique PDFs, `3,531` pages, `18,331` km) in [catalog/corpus_summary.md](catalog/corpus_summary.md); **23** Wave 1–2 guides visually triaged (`guides/<slug>/manifest.json`).
- **Stage 1 zero-click georeferencing:** **209 / 212 sheets (`98.6%`)** locked automatically across **17 guides (16 new + Moisie Gold) & 6 cartographer families** (`Goutier`, `Leduc`, `Faubert`, `Boisclair`, `Gagnon`, `Stéphane Labelle`), with **`3` distorted vintage paper sheets honestly quarantined** (`Godbout-Est s01–s03`, `ok=false`). Handles black/blue/grey/red grids, `/Rotate` pages & multi-strip mosaics, all 4 rotations, cross-zone UTM (`Z17–Z20`), mixed `NAD27/NAD83` PDFs, and unclamped 4-quadrant 1:50k Toporama verification. Across **169 consecutive sheet overlap pairs**, **167 / 169 (`98.8%`)** pass (`5.9 m` median offset, `max 20.3 m`), with only **2 real seam/distortion pairs honestly flagged** (`De Pas s04–s05` 66°00′W cross-zone seam at `289.2 m` and `Godbout-Est s05–s06` at `32.1 m`).
- **Unified multi-river GeoJSON outputs ([rivers/](rivers/)) — strict RFC 7946 (`0` legacy `crs` keys):** **8 merged rivers (`620.5 km`)**, **13** documented ambiguity `route_gaps`, **334** rapid lines (100% of new rivers profiled with live **1 m HRDEM LiDAR**), **86** camps, **16** portages, **34** access points, **181** POIs — gated strictly by Layer 1 invariants (plus 1 pre-QA guide [`aigle-desert-leduc-2022`](guides/aigle-desert-leduc-2022/) honestly gated out of `rivers/` on tributary rapid `R04-023` `+4.18 m` bank climb until Round 1 QA; `711.2 km` / `365` rapids across all 9 built guides).

| River | Cartographer Family | Mapped km | Confirmed Segs / Gaps | Rapids (1 m LiDAR) | Camps / POIs | Independent Audit & Honest Status |
|---|---|---:|---:|---:|---:|---|
| [moisie](rivers/moisie/) | Goutier (Gold Benchmark #1) | 358.1 | 1 / 0 | 127 | 46 / 113 | **Tier A** (Frozen Gold Baseline; `frozen_gold_exempt` for 5 legacy boundary overlaps) |
| [noire-roxton-falls](rivers/noire-roxton-falls/) | Charles Leduc (Wave 2) | 16.3 | 4 / 3 | 19 (100%) | 0 / 3 | **Tier A** (`9.1/10` independent audit; `qa_status=checked`, `0` fails / `0` warns) |
| [beaurivage](rivers/beaurivage/) | André Faubert (Wave 2) | 10.2 | 1 / 0 | 20 (100%) | 0 / 7 | **Tier A** (`8.6/10` independent audit; `qa_status=checked`, `0` fails / `0` warns) |
| [bonaventure](rivers/bonaventure/) | Goutier (Wave 1) | 122.9 | 9 / 9 | 128 (100%) | 36 / 39 | **Tier B+** (`8.0/10` independent audit → `post_fix_v2` fixes applied; `0` fails / `1` warn, `first_pass` pending final sign-off) |
| [saint-maurice](rivers/saint-maurice/) | Stéphane Labelle (mixed NAD27/83) | 19.6 | 2 / 1 | 8 (100%) | 0 / 4 | **Tier B+** (`7.0/10` independent audit → `strip_007` dark-seam via fix applied; `0` fails / `0` warns, `first_pass`) |
| [joseph](rivers/joseph/) | Stéphane Labelle (red NAD27) | 15.5 | 1 / 0 | 4 (100%) | 2 / 3 | **Pre-QA Layer 1 PASS** (`9.0/10` raw pipeline audit; `0` fails / `0` warns, pending R1 QA) |
| [assemetquagan](rivers/assemetquagan/) | André Faubert (NAD27 canyon) | 32.3 | 1 / 0 | 10 (100%) | 0 / 4 | **Pre-QA Layer 1 PASS** (`8.2/10` raw pipeline audit; `0` fails / `4` warns, pending R1 QA) |
| [tomifobia](rivers/tomifobia/) | Nicolas Boisclair (Wave 2) | 45.7 | 1 / 0 | 18 (100%) | 2 / 8 | **Pre-QA Layer 1 PASS** (`6.8/10` raw pipeline audit; `0` fails / `0` warns, pending R1 QA) |
| [`aigle-desert-leduc-2022`](guides/aigle-desert-leduc-2022/) | Charles Leduc (multi-river Aigle-Désert) | 90.7 | 1 / 0 | 31 (100%) | 56 / 18 | **Gated Out (Layer 1 FAIL)** — pre-QA tributary `R04-023` `+4.18 m` bank climb honestly blocked from `rivers/` pending R1 QA |

See [docs/retrospectives/wave_01_live_notes.md](docs/retrospectives/wave_01_live_notes.md) for all **27 logged empirical failure modes & pipeline upgrades** (19 Wave 0–2 discoveries + 8 post-audit `v5` systemic hardening clusters verified by independent adversarial judges).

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
