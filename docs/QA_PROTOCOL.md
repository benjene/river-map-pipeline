# QA, Validation & Acceptance Protocol

Every guide processed by `river-map-pipeline` must clear **three independent validation layers** before being promoted to `checked`. This protocol turns the empirical lessons of the Moisie pilot ("numbers caught zero of the errors visible in 2 seconds of pictures; fresh blind reviewers found 70/240 channel issues and 51/127 rapid issues") into a repeatable, scalable factory standard.

---

## Layer 1 — Automated Hard Invariants (Deterministic Gate)

Run automatically (`rivermaps.qa.invariants`) before any visual QA agent is invoked. Failures block promotion unless explicitly waived with a documented reason:

### 1.1 Georeferencing Invariants
- **Grid crossing RMS:** `< 10.0 m`, max crossing `< 20.0 m` (for gridded sheets `F2`–`F5`). Non-gridded GCP RMS `< 25.0 m` (`F6`).
- **Adjacent sheet overlap (grid lines masked):** Median offset `< 25.0 m`.
- **GRHQ / NHN water alignment:** Offset `< 25.0 m` with a sharp unique correlation peak (peak-to-2nd-peak ratio above threshold). Any uniform ~200–240 m north offset automatically triggers a **NAD27 datum alert**.
- **PDF page-to-image alignment (layered PDFs):** `≤ 0.5 pt` (~9 m).

### 1.2 Channel & Gap Topology Invariants
- **Clean geometry:** Every confirmed `channel` segment is a valid simple `LineString` with zero self-intersections, zero backward spikes/hooks (> 120° sharp reversals within 30 m), and zero 0-length artifacts.
- **Accounted gaps (Ambiguity Gap Rule):** Every spatial discontinuity (> 15 m) between consecutive confirmed segments MUST correspond 1-to-1 to an explicit record in `route_gaps` with a valid reason (`ambiguous_island_split`, `unclear_alternate_paths`, `unmarked_lake_crossing`, `cloud_obscured`, `sheet_gap`). Accidental breaks fail the gate.
- **Distance sanity:** Confirmed channel + bridged gap lengths stay within ±15% of printed km-marker intervals, and total route length is reconciled against `catalog/index.csv` `length` (accounting for multi-section or circuit structures).

### 1.3 Rapid & Feature Integrity Invariants
- **Zero same-arm overlap:** Consecutive rapids sharing `channel_relation = main_route` (or sharing the same branch) may touch at endpoints but must never overlap by > 5 m.
- **Exhaustive coverage:** 100% of extracted map rapid marks—including alternate arms, side channels, and inside `route_gaps`—produce a valid `LineString` feature (zero silently dropped features!).
- **Narrative cross-check:** Major named falls, portages, and Class III–VI rapids mentioned in the guide's intro/description text pages are matched to extracted spatial features (unmatched items flagged for review).
- **Length sanity:** Rapid geometry length vs. labelled length ratio outside `[0.4, 2.5]` emits `length_differs` flag for visual verification.
- **Schema & CRS completeness:** Valid `EPSG:4326` GeoJSON; all required fields (`guide_slug`, `source_url`, `author`, `year`, `channel_relation`, `geom_source`, `qa_status`) populated.

---

## Layer 2 — Independent Blind Visual QA (Parallel Neon XHigh Agents)

**Strict Context Isolation Rule:** Reviewer agents run in **fresh conversations** with zero access to how the pipeline generated a line, what heuristics fired, or what the expected answer is. They receive only the rendered pictures, coordinate scale headers, and the concise visual rubric (`prompts/qa_channel_reviewer.md` and `prompts/qa_rapid_reviewer.md`).

### 2.1 Georef Visual Gate (100% of Sheets)
- Render each warped sheet at 50% opacity over ESRI satellite imagery with bright cyan GRHQ shorelines overlaid.
- Reviewer verifies lake shores, river bends, islands, and road bridges align everywhere across the sheet—specifically checking corners (rotation/scale errors), seams (two photocopies taped together), and pasted insets.

### 2.2 Channel & Gap Visual Gate (100% of Channel + Gaps)
- Render every confirmed channel segment and every `route_gaps` zone in **1.5 km paired strips** into a **fresh, empty output directory**:
  - *Left panel:* Satellite imagery with confirmed channel (cyan), `route_gaps` zones (dashed yellow), extracted rapids/POIs, and subtle GRHQ outline.
  - *Right panel:* Clean satellite imagery.
  - *Header:* Exact top-left UTM `(E0, N0)`, pixel scale (`m/px`), UTM zone, and `km` range so reviewers can read off exact UTM coordinates directly!
- Parallel blind reviewers inspect batches of 15–20 strips and return strict JSON per strip:
  - `ok` — line stays cleanly in mid-channel on water, gaps are appropriate, no features missed.
  - `via` — exact `(E, N)` UTM coordinate + severity (`high`/`medium`/`low`) + reason (dry sandbar, bank hug, wooded spit, minor arm, hook).
  - `insert_gap` — `(start_E, start_N, end_E, end_N, reason)` wherever the pipeline guessed through a genuinely ambiguous split or unreadable zone.
  - `missing_feature` — visible rapid/fall/feature inside a gap or alternate arm that needs tracing.

### 2.3 Rapid & Feature Visual Gate (100% of Rapids, Falls & Portages)
- Render one **3-panel + elevation-strip card** per rapid into a fresh directory:
  - *Left panel:* Georeferenced guide page crop (showing wider context, labels, leader lines, hatch ticks, neighbouring rapids, black box showing zoom area).
  - *Center panel:* Satellite imagery with built rapid line (magenta, upstream ring), channel line + **50 m/100 m distance ruler** (cyan, `0` = center of guide marks, downstream positive), leader ends (yellow), hatch ticks (orange), and checked line if shifted (green).
  - *Right panel:* Clean satellite imagery, paired below with a compact **1 m LiDAR / 2 m ArcticDEM water-surface elevation & slope sparkline** aligned to the exact same ruler metres!
- Blind reviewer answers two decoupled questions:
  1. *Across the river:* Is the line on water, mid-channel, through the tongue (not on dry bedrock shelf or bank)? If the channel itself is off water, emit a `channel_via` / `channel_follow` fix rather than warping a single rapid.
  2. *Along the river:* Read the left panel to identify which bend/ledge/island feature is meant, match it on the clean image + elevation drop profile, and return:
     - `ok` (within ~20 m of optimal—do not nitpick minor shifts);
     - `from` / `to` ruler values (rounded to nearest 10 m) + reason;
     - `side_channel` / `alternate_arm` correction if placed on the wrong arm;
     - `open` + concise note if page marks and imagery/LiDAR genuinely cannot be reconciled (**never guess!**).

### 2.4 Mandatory Re-Check Rule
After applying overrides (`channel_via.csv`, `route_gaps.csv`, `rapid_lines.csv`), rebuild and render **every modified strip, modified rapid, and adjacent neighbour rapid** into a **new folder**, and run a fresh visual verification pass before calling `freeze`.

---

## Layer 3 — Calibration, Dual-Review Audit & Human Escalation

1. **10% Dual-Review Calibration:** On every wave, randomly route 10% of channel strips and 10% of rapid cards to **two independent blind Neon XHigh reviewers** to measure inter-reviewer agreement (target: ≥ 90% agreement on pass/fix decisions and ≤ 25 m median endpoint discrepancy). Low agreement immediately triggers prompt refinement.
2. **Human Escalation Contact Sheets:** After automated fixes and re-checks complete, bundle **only** the remaining `open` questions and low-confidence outliers onto compact **6-up contact sheets** alongside a ready-to-open QGIS review project (`qgis/<slug>_review.qgz` with `checked.gpkg` editable directly). Humans review only genuine ambiguities, never routine clean stretches.

---

## Quality & Completion Tiers (Assigned per Guide)

| Tier | Label | Criteria |
|---|---|---|
| **A** | `verified_high` | Georef RMS < 10 m, ≥ 85% channel verified on satellite/ML/LiDAR, 100% blind visual QA passed, < 10% `open` rapids |
| **B** | `verified_partial` | Full georef & blind QA passed, but > 15% channel/rapids under cloud, heavy canopy (LiDAR/GRHQ traced), or unresolved ambiguities (`route_gaps` / `open` explicitly documented) |
| **C** | `anchored_sketch_or_gridless` | Non-gridded brochure (`F6`) or 1D-referenced hand sketch (`F7`) anchored on verified channel + visually checked |
| **D** | `text_only_observations` | Non-cartographic text guide (e.g., Clermont 2002, Saucier 2019); structured observations linked to river/km where possible |
