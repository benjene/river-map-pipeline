# QA & Validation Report: `riviere-bonaventure-bernard-goutier-2021`

- **Layer 1 Automated Invariants:** PASS (fails=0, warns=3)
- **Georef Blind Visual QA:** 13/13 sheets passed
- **Traced Channel:** 129.35 km across 9 confirmed segment(s), 9 explicit route gap(s), 93.9% traced on ESRI satellite
- **Output Layer Counts:** `{'channel': 9, 'route_gaps': 9, 'rapids': 124, 'portages': 0, 'camps': 36, 'access_points': 14, 'km_markers': 27, 'pois': 39, 'sheets': 13}`

## Visual QA Round: `round1`
- **Channel strips:** 21/85 passed clean (64 with findings)

## Visual QA Round: `round2_full`
- **Channel strips:** 33/86 passed clean (53 with findings)
- **Rapid cards (124):** {'ok': 92, 'open': 4, 'channel_fix': 22, 'move': 5, 'arm_fix': 1}

## Automated Invariant Findings
- `[WARN]` **rapid_count_delta**: annotations.json has 129 rapids, outputs/rapids.geojson has 124
- `[WARN]` **lidar_uphill_rapid**: Rapid R10-088 has negative LiDAR drop (-0.73 m) — check orientation/bank clip
- `[WARN]` **lidar_bluff_spike**: Rapid R10-092 climbs +4.2 m above endpoints — channel likely detoured onto cliff/bank

