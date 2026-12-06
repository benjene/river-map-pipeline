# Georeferencing report, session A1

Generated 2026-11-20 by `scripts/07_report.py`. Do not edit by hand; rerun the script.

All 29 sheets are georeferenced from their printed UTM grid (NAD83, zone 19, EPSG:26919).
Every sheet is printed upside down: grid north points down the page (rotation 180 degrees).

## Summary

| Check | Target | Result |
|---|---|---|
| 1. Grid fit, worst sheet RMS | 13 m (2 px at 200 dpi) | 4.2 m |
| 1. Grid fit, worst single grid crossing | 13 m | 8.5 m |
| 2. Sheet overlap, 28 adjacent pairs | under 30 m | 2.2 to 9.6 m, 0 not ok |
| Extra: river line on the map's water (28 sheets) | most of the line | 94% to 100% within 30 m |
| Extra: offset from the federal Toporama map (29 sheets) | under 30 m | 3.4 to 19.0 m; mean +3.4 m east, +6.6 m north |
| Extra: base image placement on the page | under 1 px (0.48 pt) | at most 0.45 pt, 8.1 m on the ground |

## Per sheet

Easting and northing give the frame extent in km (UTM 19). Grid fit is the residual at the
grid crossings. River fit is the share of the user's river line, where it crosses the sheet,
lying within 30 m of blue on the map. Toporama is the measured offset of the sheet's water
from the federal web map. Placement is the offset between the base image and the rendered PDF page.

| Sheet | Source | Page | NTS | Easting km | Northing km | Scale 1: | Grid points | Fit RMS m | Fit max m | River km | River fit | Toporama m | Placement m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | De Mille PDF | 5 | 23G02 | 660.2-670.0 | 5870.0-5882.5 | 49931 | 108 | 3.1 | 5.0 | 0 | no line | 3.4 | 4.4 |
| 2 | De Mille PDF | 6 | 23B16 | 665.0-674.8 | 5858.5-5871.0 | 49948 | 108 | 2.9 | 4.8 | 13.3 | 100% | 6.7 | 6.7 |
| 3 | De Mille PDF | 7 | 23B15 | 663.1-672.9 | 5847.0-5859.5 | 49958 | 108 | 3.7 | 6.1 | 24.3 | 100% | 6.4 | 5.6 |
| 4 | De Mille PDF | 8 | 23B10 | 661.0-670.7 | 5835.5-5848.0 | 49927 | 108 | 3.7 | 6.2 | 13.7 | 94% | 8.0 | 5.9 |
| 5 | De Mille PDF | 9 | 23B10 | 660.8-670.5 | 5824.1-5836.6 | 49930 | 120 | 2.9 | 4.8 | 13.3 | 100% | 13.4 | 5.2 |
| 6 | Ashuanipi deck | 10 | 23B07 | 658.8-668.5 | 5812.5-5825.0 | 49894 | 120 | 3.0 | 6.5 | 18.5 | 100% | 6.5 | 2.1 |
| 7 | Ashuanipi deck | 11 | 23B07 | 652.7-662.5 | 5800.9-5813.3 | 49905 | 130 | 3.7 | 6.6 | 27.3 | 100% | 4.9 | 1.5 |
| 8 | Ashuanipi deck | 12 | 23B07 | 646.9-656.7 | 5789.4-5801.8 | 49907 | 120 | 3.2 | 5.0 | 15.0 | 100% | 10.4 | 2.5 |
| 9 | Ashuanipi deck | 13 | 23B02 | 643.5-653.2 | 5777.7-5790.2 | 49920 | 130 | 2.9 | 5.7 | 13.5 | 100% | 9.4 | 3.2 |
| 10 | Ashuanipi deck | 14 | 23B02 | 647.9-657.6 | 5766.2-5778.7 | 49910 | 120 | 2.7 | 5.3 | 13.4 | 100% | 6.1 | 2.2 |
| 11 | Ashuanipi deck | 15 | 22O15 | 652.8-662.6 | 5754.8-5767.2 | 49923 | 130 | 4.2 | 8.5 | 15.3 | 100% | 6.0 | 2.0 |
| 12 | Ashuanipi deck | 17 | 22O15 | 661.4-671.1 | 5745.1-5757.6 | 49933 | 120 | 3.4 | 6.8 | 15.9 | 100% | 4.4 | 0.8 |
| 13 | Ashuanipi deck | 18 | 22O16 | 670.2-679.9 | 5736.4-5748.8 | 49930 | 108 | 3.0 | 5.6 | 14.2 | 100% | 6.2 | 1.1 |
| 14 | Ashuanipi deck | 19 | 22O09 | 674.4-684.1 | 5724.9-5737.4 | 49907 | 130 | 3.6 | 5.8 | 16.5 | 100% | 6.0 | 3.0 |
| 15 | Ashuanipi deck | 20 | 22O09 | 677.8-687.5 | 5713.4-5725.9 | 49914 | 120 | 3.2 | 7.0 | 16.2 | 100% | 7.3 | 0.2 |
| 16 | Ashuanipi deck | 21 | 22O08 | 680.6-690.3 | 5701.9-5714.4 | 49926 | 120 | 3.5 | 6.0 | 16.5 | 100% | 6.7 | 2.1 |
| 17 | Ashuanipi deck | 22 | 22O08 | 683.2-693.0 | 5690.4-5702.9 | 49918 | 108 | 3.8 | 6.1 | 14.2 | 100% | 11.2 | 2.0 |
| 18 | Ashuanipi deck | 23 | 22O08 | 684.0-693.8 | 5679.0-5691.5 | 49941 | 108 | 3.1 | 6.2 | 15.3 | 100% | 15.2 | 5.6 |
| 19 | Ashuanipi deck | 24 | 22O01 | 686.7-696.4 | 5667.5-5680.0 | 49909 | 120 | 3.1 | 5.5 | 14.1 | 100% | 8.8 | 0.2 |
| 20 | Ashuanipi deck | 25 | 22O01 | 683.6-693.4 | 5656.0-5668.5 | 49939 | 120 | 3.5 | 5.2 | 15.6 | 100% | 14.9 | 5.6 |
| 21 | Ashuanipi deck | 26 | 22J16 | 679.3-689.0 | 5644.4-5656.9 | 49949 | 108 | 3.0 | 4.8 | 17.8 | 100% | 7.5 | 5.4 |
| 22 | Ashuanipi deck | 27 | 22J16 | 676.3-686.0 | 5633.0-5645.4 | 49909 | 108 | 3.0 | 5.6 | 21.3 | 100% | 3.7 | 3.5 |
| 23 | Ashuanipi deck | 28 | 22J16 | 682.7-692.5 | 5621.5-5633.9 | 49904 | 120 | 3.3 | 5.1 | 16.8 | 100% | 9.0 | 4.1 |
| 24 | Ashuanipi deck | 29 | 22J09 | 691.4-701.1 | 5611.5-5624.0 | 49917 | 120 | 3.6 | 6.7 | 17.1 | 100% | 12.3 | 1.4 |
| 25 | Ashuanipi deck | 30 | 22J09 | 697.0-706.8 | 5600.1-5612.6 | 49917 | 108 | 3.1 | 6.3 | 17.1 | 100% | 14.1 | 2.9 |
| 26 | Ashuanipi deck | 31 | 22J08 | 699.4-709.2 | 5588.6-5601.1 | 49906 | 130 | 3.1 | 5.8 | 17.9 | 100% | 11.6 | 3.1 |
| 27 | Ashuanipi deck | 32 | 22J08 | 697.4-707.2 | 5577.3-5589.8 | 49923 | 120 | 3.7 | 6.4 | 14.9 | 100% | 8.1 | 2.5 |
| 28 | Ashuanipi deck | 33 | 22J08 | 696.1-705.8 | 5566.1-5578.5 | 49918 | 108 | 4.2 | 7.0 | 11.9 | 100% | 13.7 | 8.1 |
| 29 | Ashuanipi deck | 34 | 22J01 | 704.6-714.4 | 5562.2-5574.6 | 49925 | 120 | 3.8 | 6.7 | 19.9 | 100% | 19.0 | 7.6 |

## Check 2: overlaps between sheets

Map content in the overlap of two sheets is matched after masking the grid lines. Offset is
the disagreement between the two independent transforms. Match is the correlation at the best
position (1 is identical); second best is the highest value more than 16 m away.

| Sheets | Overlap km2 | Offset m | East m | North m | Match | Second best | Verdict |
|---|---|---|---|---|---|---|---|
| 1-2 | 4.84 | 4.9 | 3.3 | 3.6 | 0.833 | 0.193 | ok |
| 2-3 | 7.55 | 9.0 | 6.4 | 6.3 | 0.801 | 0.201 | ok |
| 3-4 | 7.21 | 8.8 | -8.2 | 3.1 | 0.82 | 0.121 | ok |
| 4-5 | 10.01 | 3.6 | 3.2 | 1.6 | 0.754 | 0.174 | ok |
| 5-6 | 6.81 | 2.6 | -0.4 | -2.6 | 0.821 | 0.137 | ok |
| 6-7 | 3.12 | 3.3 | 1.0 | -3.1 | 0.864 | 0.048 | ok |
| 7-8 | 3.83 | 9.1 | -1.2 | 9.0 | 0.857 | 0.076 | ok |
| 8-9 | 5.46 | 4.6 | 3.9 | 2.5 | 0.843 | 0.292 | ok |
| 9-10 | 5.22 | 3.5 | -1.7 | -3.1 | 0.833 | 0.218 | ok |
| 10-11 | 4.72 | 4.4 | -4.3 | -1.1 | 0.853 | 0.141 | ok |
| 11-12 | 3.41 | 2.5 | -0.3 | -2.5 | 0.875 | 0.35 | ok |
| 12-13 | 3.5 | 3.2 | -3.0 | 1.0 | 0.852 | 0.178 | ok |
| 13-14 | 5.59 | 5.0 | 3.0 | 4.0 | 0.889 | 0.282 | ok |
| 14-15 | 6.22 | 6.9 | -6.8 | 1.5 | 0.858 | 0.175 | ok |
| 15-16 | 6.87 | 7.5 | 4.6 | 5.9 | 0.827 | 0.048 | ok |
| 16-17 | 7.01 | 8.1 | 2.0 | 7.8 | 0.819 | 0.16 | ok |
| 17-18 | 9.46 | 3.6 | -1.8 | 3.1 | 0.834 | 0.239 | ok |
| 18-19 | 6.97 | 2.8 | -2.7 | -0.5 | 0.83 | 0.065 | ok |
| 19-20 | 6.43 | 9.0 | 4.2 | 8.0 | 0.85 | 0.132 | ok |
| 20-21 | 4.65 | 3.6 | -3.0 | -2.0 | 0.822 | 0.277 | ok |
| 21-22 | 7.13 | 9.6 | -4.9 | 8.3 | 0.845 | 0.124 | ok |
| 22-23 | 3.25 | 4.8 | 4.4 | 1.9 | 0.824 | 0.201 | ok |
| 23-24 | 2.74 | 2.2 | -1.4 | -1.7 | 0.825 | 0.05 | ok |
| 24-25 | 4.27 | 5.4 | 0.7 | 5.3 | 0.852 | 0.193 | ok |
| 25-26 | 7.34 | 2.3 | -2.2 | 0.1 | 0.842 | 0.151 | ok |
| 26-27 | 9.14 | 5.3 | -4.3 | 3.1 | 0.865 | 0.041 | ok |
| 27-28 | 10.31 | 5.3 | -0.6 | 5.3 | 0.808 | 0.105 | ok |
| 28-29 | 10.09 | 8.6 | 8.6 | -0.6 | 0.785 | 0.26 | ok |

## Notes

- Sheet 1: river line does not cross this sheet.
- Sheet 4: 94% of the river line is within 30 m of map water (98% within 100 m). Not a georeferencing error: the sheet passes the other checks. On sheet 4 the rest is one 820 m stretch in the Lac Opocopa narrows, drawn as pale stippled shallows that the blue test does not count as water.
- Grid labels were read by eye; the readings are in `georef/grid_labels.csv`. A misread would move a
  sheet by a whole kilometre and would fail the overlap, river and Toporama checks.
- Source files: `logs/georef_fit.csv`, `logs/check_overlaps.csv`, `logs/check_river.csv`,
  `logs/check_toporama.csv`, `logs/check_placement.csv`.
