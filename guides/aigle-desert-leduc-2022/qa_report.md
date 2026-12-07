# QA & Validation Report: `aigle-desert-leduc-2022`

- **Layer 1 Automated Invariants:** FAIL (fails=1, warns=3)
- **Georef Blind Visual QA:** 5/5 sheets passed
- **Traced Channel:** 90.7 km across 1 confirmed segment(s), 0 explicit route gap(s), 85.1% traced on ESRI satellite
- **Output Layer Counts:** `{'channel': 1, 'route_gaps': 0, 'rapids': 31, 'portages': 1, 'camps': 56, 'access_points': 16, 'km_markers': 24, 'pois': 18, 'sheets': 5}`

## Automated Invariant Findings
- `[WARN]` **georef_paper_plate_distortion**: Sheet 2 has 1:50k corner distortion 36.8 m (25-42 m NTS paper range)
- `[WARN]` **georef_paper_plate_distortion**: Sheet 4 has 1:50k corner distortion 30.1 m (25-42 m NTS paper range)
- `[WARN]` **georef_paper_plate_distortion**: Sheet 5 has 1:50k corner distortion 31.8 m (25-42 m NTS paper range)
- `[FAIL]` **lidar_bank_climb**: Rapid R04-023 climbs +4.18 m uphill after reaching lower water (bank/cliff excursion)

