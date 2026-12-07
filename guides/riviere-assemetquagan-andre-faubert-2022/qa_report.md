# QA & Validation Report: `riviere-assemetquagan-andre-faubert-2022`

- **Layer 1 Automated Invariants:** PASS (fails=0, warns=4)
- **Georef Blind Visual QA:** 3/3 sheets passed
- **Traced Channel:** 32.42 km across 1 confirmed segment(s), 0 explicit route gap(s), 91.9% traced on ESRI satellite
- **Output Layer Counts:** `{'channel': 1, 'route_gaps': 0, 'rapids': 10, 'portages': 0, 'camps': 0, 'access_points': 3, 'km_markers': 14, 'pois': 4, 'sheets': 3}`

## Visual QA Round: `round1`
- **Channel strips:** 0/22 passed clean (22 with findings)
- **Rapid cards (11):** {'channel_fix': 6, 'ok': 2, 'open': 1, 'move': 1, 'arm_fix': 1}

## Automated Invariant Findings
- `[WARN]` **georef_paper_plate_distortion**: Sheet 2 has 1:50k corner distortion 29.0 m (25-42 m NTS paper range)
- `[WARN]` **georef_internal_seam**: Sheet 2 has internal source-map seam (spread=44.6 m)
- `[WARN]` **georef_paper_plate_distortion**: Sheet 3 has 1:50k corner distortion 33.0 m (25-42 m NTS paper range)
- `[WARN]` **rapid_count_delta**: annotations.json has 13 rapids, outputs/rapids.geojson has 10

