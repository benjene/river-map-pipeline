# Checks of the channel line

The channel (`data/channel/moisie_channel.gpkg`) is traced from the guide's pages and satellite imagery only (`scripts/17_trace_channel.py`). Written by `scripts/18_check_channel.py`.

## Channel length between the guide's km markers

70 legs of a marked 5 km: channel length median 5143 m, shortest 4490 m, longest 5905 m; total 358.1 km for a marked 350 km (2.3% longer).

Legs outside 4.4 to 5.8 km: km 125-120: 5905 m

Windows: 407; traced on satellite water 365, on the sheets' water 42, coarse route kept 0.

Windows with 20 m or more over land-looking ground, or a join of 30 m or more: 4

| leg | window | traced on | over land | join | share on water |
|---|---|---|---|---|---|
| km 335-330 | 4 | satellite | 48 m | 0.7 m | 0.844 |
| km 330-325 | 3 | satellite | 80 m | 67.8 m | 0.935 |
| km 300-295 | 2 | satellite | 26 m | 77.1 m | 0.97 |
| km 55-50 | 5 | satellite | 38 m | 1.0 m | 0.931 |

## Points set by hand

58 points in `overrides/channel_via.csv`; the line passes within 30 m of 50 of them.

Further off (the point is not water in its window, or the window is traced on a base map that has the river elsewhere, or the line was rounded off in wide water):

| easting | northing | from the line | reason given |
|---|---|---|---|
| 701168 | 5583469 | 38 m | km 36.3: the path ran along the east bank of the wide dark reach with a sharp corner; mid- |
| 708978 | 5569986 | 32 m | km 7.9: the path went behind the bars of the estuary along the south-east shore; the open  |
| 679777 | 5731070 | 30 m | km 232.0: the path went round the upper white patch through the dark eddy bay north-east o |
| 700664 | 5582406 | 47 m | km 35.0: the line ran along one bank with a sharp corner (round 2 review); mid-river |
| 687388 | 5708112 | 30 m | km 202.0: the line ran 10 m from the outer bank of a bend 80 m wide (round 2 review); mid- |
| 703317 | 5595635 | 30 m | km 51.8: the line ran 10 to 25 m from the outer bank of a bend 140 m wide (round 2 review) |
| 696410 | 5621222 | 30 m | km 86.1: a right-angled hook at the seam between two images (round 2 review); straight thr |
| 702787 | 5595468 | 59 m | as above |

## Reviewed rapids against the channel

Rapids compared: 127 (from `overrides/rapids_checked.gpkg`). The rapids were placed along the user's line and looked at one by one; the channel was traced without that line.

| mean distance of the rapid's line from the channel | rapids |
|---|---|
| 0 to 5 m | 122 |
| 5 to 15 m | 0 |
| 15 to 40 m | 0 |
| 40 to 150 m | 0 |
| over 150 m | 5 |

Rapids more than 15 m from the channel on average:

| id | label | length | mean | max | flags |
|---|---|---|---|---|---|
| R09-897.0 | Chutes | 1691 m | 665 m | 1270 m |  |
| R07-625.0 | Non coté | 88 m | 620 m | 647 m |  |
| R07-626.0 | Chutes | 267 m | 609 m | 720 m |  |
| R07-631.0 | Non coté | 156 m | 573 m | 602 m |  |
| R07-627.0 | Non coté | 821 m | 434 m | 744 m |  |

## The user's line against the channel (comparison only)

Channel 358.1 km; user's main line 433.2 km. Distance from the channel to the nearest line of the user's, sampled every 25 m: median 9 m, 90% under 44 m, 99% under 537 m, largest 1038 m.

0.3% of the channel follows a side branch of the user's line, not its main line.

Stretches where the channel is more than 120 m from every line of the user's (13, 13.1 km in all):

| km from km 0 | length | farthest apart | at (UTM 19N) |
|---|---|---|---|
| 358.13 to 356.73 | 1400 m | 903 m | 664026 5823682 |
| 355.35 to 355.00 | 350 m | 156 m | 664985 5821736 |
| 350.48 to 350.20 | 275 m | 150 m | 665900 5817408 |
| 335.58 to 334.45 | 1125 m | 350 m | 660775 5808653 |
| 333.95 to 331.93 | 2025 m | 1038 m | 659235 5809181 |
| 309.03 to 308.88 | 150 m | 134 m | 650805 5793124 |
| 105.73 to 105.55 | 175 m | 137 m | 684173 5631916 |
| 92.70 to 92.35 | 350 m | 131 m | 691051 5623286 |
| 82.65 to 81.83 | 825 m | 361 m | 697213 5618229 |
| 75.25 to 74.88 | 375 m | 207 m | 698416 5611437 |
| 11.08 to 10.40 | 675 m | 188 m | 711739 5571444 |
| 8.88 to 7.10 | 1775 m | 222 m | 709516 5570211 |
| 3.73 to 0.15 | 3575 m | 692 m | 708299 5566328 |

