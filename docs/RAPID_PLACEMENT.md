# Tracing River Channels & Placing Rapids, Portages, and POIs

This guide generalizes the four-round Moisie methodology (`RAPID_PLACEMENT.md` and `RAPID_LESSONS.md`) across all 389 guides—incorporating **explicit ambiguity gaps**, **exhaustive feature marking**, **Quebec 1 m LiDAR / 2 m ArcticDEM drop detection**, and **active-learning ML water segmentation**.

---

## 1. Non-Negotiable Ground Rules

1. **Never guess an unclear route — leave an explicit gap ("hole") instead.**
   Wherever the route is genuinely unclear or has alternate paths without clear evidence of which way paddlers go (e.g., an island split with neither arm rated/marked, a braided delta, an unmarked wide lake crossing, or an unreadable cloud gap), **stop the confirmed channel line before the ambiguity and resume it after**, logging the break in `route_gaps`.
2. **Always mark EVERY rapid, fall, camp, portage, access point, and POI visible.**
   A gap in the route line NEVER suppresses features. Rapids and falls inside route gaps, on alternate island arms, or on side channels are traced locally mid-channel along their own water arm and tagged `channel_relation = in_route_gap | alternate_arm | side_channel`.
3. **Combine all four witnesses — trust none alone.**
   - **Guide page:** Which route/arm, which feature is meant, order among bends/islands, grade, labelled length, historical notes. (*Do not trust* for exact river bank geometry or ±30–110 m along-river spot.)
   - **Satellite imagery (ESRI z16 + MFFP ortho fallback):** Where water, whitewater, islands, rock shelves, and sandbars are. (*Do not trust alone* under cloud, canyon shade, dark green ruffled water, or overhanging forest canopy.)
   - **Elevation (Quebec 1 m LiDAR MNT / 2 m ArcticDEM):** Water-surface drops, steep ledges, and valley troughs—works even on silty, dark-green, and tree-canopied rivers where whitewater is invisible!
   - **Vector hydrography (GRHQ / NHN):** Connectivity for narrow creeks and cross-check for water presence. (*Do not trust* blindly on shifting sandbars or outdated meanders.)
4. **Draw confirmed channel segments once and cut main-route rapids from them.**
   Never trace consecutive main-route rapids independently—they will disagree around islands and overlap.
5. **A map mark is never a vertex of the line.**
   Leader ends sit on banks (50–150 m back from water). Aim channel/local paths 250–300 m past marks and cut back.
6. **Pictures catch errors; summary numbers hide them.**
   Every channel segment, gap, and rapid is inspected visually by blind reviewers before freezing.

---

## 2. Step 1 — Route Backbone & Ambiguity Gap Detection

### Building the Ordered Route Graph (With or Without km Markers)
Unlike Moisie (which had clean 5 km markers end-to-end), many guides in `AllMaps/` have no km markers, short 5–15 km runs, or multi-branch canoe circuits:
1. **Ordered Waypoints:** Assemble the sequence from whatever anchors the guide provides:
   - Put-in (`access_points`) → printed km markers (if present) → ordered rated rapids & portage landings along the river → route arrows → take-out.
   - For multi-branch canoe circuits (Wave 5: SEPAQ / Papineau-Labelle / ZEC loops), represent the route as a directed graph of named branches (`branch_id`) joined at lake/confluence nodes rather than a single linear line.
2. **Fused Coarse Water Grid (8 m resolution):**
   - Combine the georeferenced guide's base-map water mask (if colour) with **GRHQ / NHN vector water polygons & buffered centerlines**.
   - Mid-water is cheapest; land carries high penalty (150/px) so paths jump small label boxes without cutting meander necks.
3. **Rated-Rapid Arm Selection vs. Explicit Ambiguity Gaps:**
   - Around every island split or braid (separated > 60 m):
     - If **one arm** contains rated rapids (`R1`–`R6`, `S1`–`S6`, `EV`), a km marker, a route arrow, or explicit text guidance ("passer à droite"), force the route through that arm.
     - If **neither arm** has disambiguating evidence—or **both arms** are plausible unmarked alternates of similar width/flow—**do NOT guess!** Cut the route backbone at the upstream split and resume at the downstream confluence, creating an explicit `route_gaps` entry (`reason = ambiguous_island_split` or `unclear_alternate_paths`).
   - Similarly, on wide unmarked lakes where the guide draws no route line and no shoreline waypoints/camps anchor the crossing, leave a documented `unmarked_lake_crossing` gap unless the put-in/outlet crossing is straight and unambiguous.

---

## 3. Step 2 — Fine Channel Refinement (Imagery + LiDAR + ML Water)

Each confirmed backbone leg is walked in overlapping **900 m windows**:

1. **Water / Whitewater / Sandbar / Canopy Classification:**
   - **Waves 1–2 (Generalized Classical + LiDAR):**
     - `SatWater` two-round local classifier (seeded from blackest/cleanest water pixels inside the window; foam & broken water count as channel; smooth warm bright patches with `B - R` shift count as dry sandbars, guarded by the 40% pale-image guard and seam-cut guard from Moisie).
     - **LiDAR / ArcticDEM Guard (New):** Compute height above local water surface (HAND) along the window. Ground > 1.5 m above the water surface cannot be channel (immediately eliminates bank climbing, dry rock shelves, and wooded spits!).
   - **Wave 3+ (Colab-Trained ONNX Multimodal Segmenter `M1`):**
     - 6-channel input: ESRI RGB + LiDAR/ArcticDEM slope & relative height + GRHQ water distance → calibrated per-pixel probabilities for `open_water`, `whitewater`, `sandbar_dry_rock`, `shadow_canopy`, `land`.
2. **Mid-Channel Cost Surface:**
   - Water is cheaper further from shore, **capped at 60 m** (beyond 60 m only 25% of extra distance benefit is kept so wide bays/eddies don't pull the line off-course).
   - Whitewater/foam pixels are explicitly cheap (never skirted!).
   - Water > 60 m off the coarse arm incurs progressive penalty so the fine path stays in the selected arm.
3. **Multi-Source Agreement & Fallbacks:**
   - The satellite/ML path must stay within 20 m of fused GRHQ+base-map water for ≥ 95% of its length and recover ≥ 40% of effective width (after subtracting detected sandbars).
   - **Narrow tree-canopied creeks (< 15 m wide):** When canopy covers the water on imagery, route along the **1 m LiDAR valley/stream trough constrained to GRHQ**, flagged `canopy_obscured_lidar_traced`.
   - **Cloud / haze windows:** First query fallback imagery (**Quebec MFFP orthos / ESRI Wayback**). If still obscured, fall back to GRHQ + base map (if unambiguous single channel, flagged `cloud_unverified`) OR insert a `route_gaps` hole (`cloud_obscured`) if the channel path is uncertain.
4. **Aim-Past Window Stitching & Smoothing:**
   - Aim each window 300 m past its end and trim back so no segment ever hooks toward a bank or seam.
   - Smooth adaptively over `0.7 × shore_distance` (keeps narrow canyons sharp while removing wide-water staircases) and 45 m across window joints.
   - Preserve all intentional `route_gaps` holes—never bridge across a logged gap!

---

## 4. Step 3 — Rapid Lines & Feature Placement

### Multi-Witness Rapid Placement
1. **Main-route rapids (`channel_relation = main_route`):**
   - Project the rapid's guide marks (prefer **hatch ticks** over bank leader ends when both exist) onto the confirmed channel segment.
   - If only one leader exists—or the drawn span is < 60% of the labelled length—initialize a window of `labelled_length_m` centered on the mark (noting Moisie's lesson: single-leader ledges/falls typically sit 35–115 m *downstream* of the mark in the pool!).
2. **Alternate-arm, side-channel & in-gap rapids (`alternate_arm` | `in_route_gap` | `side_channel`):**
   - **Every visible rapid/fall is traced even if no main route line passes through it!**
   - Trace a local mid-channel line on the rapid's own water arm (aiming 250 m upstream & downstream on satellite + LiDAR + GRHQ water and cutting back to the rapid extent).
3. **Three-Witness Extent Refinement:**
   - Sample **both** satellite whitewater intensity and **1 m LiDAR / 2 m ArcticDEM elevation** every 5 m along the channel around the marks (±120 m).
   - Compute local water-surface slope (`m/km`) and discrete vertical drops (`lidar_drop_m`).
   - Snap ledges, falls, chutes, and short grade III–VI rapids onto the combined `(whitewater + elevation-drop)` peak within ±100 m **only if**:
     - the peak does not cross into a neighbouring rapid's marks;
     - the resulting length stays consistent with the labelled length (e.g., an `RIII 100 m` does not balloon to 300 m);
     - for a `"Chute(s)"` stub (20 m) vs. bracket, draw the actual whitewater/drop band (typically 45–100 m at stubs).
   - Where neither whitewater nor LiDAR drop shows (flat swifts, grade I, silty/low-res DEM), keep the projected guide marks and flag `no_white_or_drop`.
   - Enforce **zero overlap** between consecutive rapids on the same arm (adjacent rapids meet cleanly at a pinch or pool boundary).

### Portages, Camps, Access Points, km Markers & POIs
- **Portages:** Snap upstream & downstream landings to the nearest water bank; trace the dashed portage trail from the georeferenced map (refined onto visible trail/road clearings on imagery when crisp); attach `length_m`, `bank` (`left`/`right`), and verbatim notes.
- **Camps, Access Points, Hazards & POIs:** Keep exact georeferenced dot/icon position (never dragged into mid-river); tag `river_side` (`left`/`right` relative to downstream flow where known), `dist_km`, capacity/quality code, and notes.
- **km Markers:** Project onto nearest confirmed channel point (recording `offset_from_channel_m` as a sanity check).

---

## 5. Overrides & Freezing Checked Geometry

Never tune global heuristics to fix a single eccentric spot (Moisie Lesson #7). Every guide carries clean, auditable override files in `guides/<slug>/overrides/`:

| File | Schema | Purpose |
|---|---|---|
| `channel_via.csv` | `easting,northing,epsg,reason` | Point a confirmed channel segment must pass through (fixes wrong side of a bar, bank hug, or minor arm) |
| `route_gaps.csv` | `start_e,start_n,end_e,end_n,epsg,reason` | Explicit gap ("hole") to carve out of `channel` where the route or alternate paths are unclear |
| `channel_follow.csv` | `rapid_id,reason` | Checked rapid line the channel must follow (e.g., around a dry shelf/gully beside a fall) |
| `rapid_lines.csv` | `id,action,value,reason` | Hand adjustment along the channel ruler (`from`, `to` in metres, `keep`, `side_channel`) |
| `checked.gpkg` | Frozen GeoPackage (`status`: `checked` \| `open`, `note`, geometry fingerprint) | Preserves every visually QA'd or QGIS-edited line so future pipeline/model upgrades never silently overwrite reviewed work—instead reporting drift in `qa_drift.csv` |

---

## 6. Known Pitfalls Never to Repeat (From Moisie Rounds 1–4)

1. Do **not** cut rapids from OSM or coarse external lines.
2. Do **not** trace from bank leader-end to leader-end (creates bank "horseshoes").
3. Do **not** train a local water classifier directly on the full 1:50,000 topo blue band (3× too wide in canyons).
4. Do **not** apply hard 97% water-pixel acceptance thresholds (foam & wet rock aren't dark water).
5. Do **not** fill base-map water blindly over missing image water (turns point bars into water).
6. Do **not** reward shore distance without a 60 m cap (drags channel into every side bay).
7. Do **not** judge re-runs from an un-emptied picture folder (distances shift by metres; always render reviews into a fresh timestamped folder!).
8. Do **not** leave a global algorithm change un-reviewed—any method or model upgrade requires re-checking affected strips and checking `qa_drift.csv`.
