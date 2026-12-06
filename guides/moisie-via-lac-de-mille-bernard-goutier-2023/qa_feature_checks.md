# Feature checks (PLAN.md checks 3 to 7)

Sheets built: 7, 18, 28. Written by `scripts/14_check_features.py`.

## Check 3: river fit (target 150 m, lake stretches left out)

| Layer | Features | Within 150 m | Worst | Outliers |
|---|---|---|---|---|
| km markers | 9 (plus 0 on a lake) | 7 | 242 m | K170-18 242 m, K020-28 159 m |
| rapids along the line | 27 rapids (4 of them along a side branch of the line) | 27 | leader ends up to 792 m from the coarse line | none |

The line is the channel traced from the guide's pages and satellite imagery
(scripts/17_trace_channel.py). A rapid counts as along it when its marks look onto the
channel's water; one behind an island is on another arm and is listed as a side branch.

## Check 3b: rapids against the satellite image

Every rapid line is a stretch of the mid-channel path through the water classified on ESRI
World Imagery (scripts/satwater.py), cut level with the guide's leader ends, then compared
with the white water along the channel. Pictures of each rapid with the guide's page and the
image side by side: scripts/16_review_rapids.py.

| What | Count | Which |
|---|---|---|
| traced on satellite water | 17 of 27 | |
| image no use here, traced on the sheet or not traced | 6 | R07-607.0, R28-2120.0, R28-2126.0, R28-2145.0, R28-2153.0.0, R28-2153.0.1 |
| part of the line over ground that looks like land on the image | 0 | none |
| moved along the channel onto white water by the script | 0 | none |
| white water seen nearby, not moved (another rapid's stretch, or too far) | 0 | none |
| placed by hand (overrides/rapid_lines.csv) | 4 | R07-607.0 -73 m, R07-666.2 -92 m, R07-682.1 -27 m, R07-694.0 -40 m |
| on other water than the channel, or drawn by hand (line kept as checked) | 4 | R07-625.0, R07-626.0, R07-627.0, R07-631.0 |
| checked, with a question still open (overrides/rapids_checked.gpkg, `note`) | 5 | R07-601.0, R07-682.0, R07-698.0, R28-2120.0, R28-2153.0.1 |

Checked rapids keep their place along the river. Placed afresh by the script, without the
checked lines, 20 of 27 would have both ends within 10 m of where they are kept, 24 within 25 m;
further off: R07-601.0, R28-2126.0, R07-626.0 (`logs/rapid_drift.csv`).

## Check 4: km order

Distance along the line must rise with the km label. A step of 5 km on the map should be about
5 km on the line (4 to 6.5 accepted; lake stretches are schematic and only reported).

| From | To | Map step | Line step | Result |
|---|---|---|---|---|
| 20 | 25 | 5 km | 4.91 km | ok |
| 165 | 170 | 5 km | 5.27 km | ok |
| 170 | 175 | 5 km | 5.54 km | ok |
| 315 | 320 | 5 km | 5.17 km | ok |
| 320 | 325 | 5 km | 5.31 km | ok |
| 325 | 330 | 5 km | 5.16 km | ok |

## Check 5: labelled length against drawn length

Flagged when the difference is over 100 m, or over 30% and over 40 m.

| Layer | With a labelled length | Agree | Flagged |
|---|---|---|---|
| rapids | 20 | 19 | R07-682.0 label 105 m, drawn 160 m |
| portages | 3 | 3 | none |

6 rapids are drawn too short to measure (one leader, or two leaders on the same hatch): their line
is the labelled length centred on the drawn position (`geom_method` ends in `+label_length`).

## Check 6: completeness

Every paragraph of text on the slide is one of: a feature label, a note attached to a feature, a
stand-alone note or name, page furniture, or hidden under a later box.

| Sheet | Paragraphs | Rapid labels | Camp codes | Km numbers | Portage lengths | Notes and names | Rescue boxes | Furniture | Hidden | Unaccounted | Dots unused | Hatch groups unused | Dashed lines unused |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 7 | 58 | 21 | 7 | 4 | 3 | 9 | 1 | 8 | 0 | 0 | 0 | 13 | 1 |
| 18 | 22 | 1 | 2 | 3 | 0 | 5 | 1 | 7 | 2 | 0 | 0 | 0 | 0 |
| 28 | 27 | 9 | 0 | 2 | 0 | 6 | 1 | 6 | 0 | 0 | 1 | 3 | 0 |

Unused hatch groups are ticks between the two leaders of a rapid that already has its ends, or
ticks of the other colour inside a mixed hatch. They carry no feature of their own.

## Check 7: round trip

Final features drawn back on the printed page:

- sheet 7: 43 features, `work/annot/roundtrip/sheet07_dm.png` (and six tiles `_t01`..`_t06`)
- sheet 18: 11 features, `work/annot/roundtrip/sheet18_ash.png` (and six tiles `_t01`..`_t06`)
- sheet 28: 9 features, `work/annot/roundtrip/sheet28_ash.png` (and six tiles `_t01`..`_t06`)

## Review list

| Sheet | Id | What | Why |
|---|---|---|---|
| 7 | K330-07 |  | not_checked_on_imagery |
| 7 | P07-732 | 1,8 km | shares_trail_with:P07-733 |
| 7 | P07-733 | 800 m | target_by_override |
| 7 | R07-607.0 | RI 100 m | not_checked_on_imagery, placed_by_hand |
| 7 | R07-625.0 | Non coté | side_channel |
| 7 | R07-626.0 | Chutes | side_channel |
| 7 | R07-627.0 | Non coté | side_channel |
| 7 | R07-631.0 | Non coté | side_channel |
| 7 | R07-666.2 | Chutes | placed_by_hand, wording_changed_since_demille |
| 7 | R07-682.0 | RII 105 m | label 105 m, drawn 160 m |
| 7 | R07-682.1 | Chutes | placed_by_hand, wording_changed_since_demille |
| 7 | R07-694.0 | RIII 100 m | placed_by_hand |
| 7 | s595.0 | dashed line | a dashed line that is no portage trail (288 pt long) |
| 18 | K170-18 | km 170 | printed dot 242 m from the river line (wide reach or coarse line) |
| 18 | t1507.0 | Rescue options: | text hidden under a later box on the slide: left out |
| 18 | t1507.1 | Helicopter at or near campsites and flat | text hidden under a later box on the slide: left out |
| 28 | K020-28 | km 20 | printed dot 159 m from the river line (wide reach or coarse line) |
| 28 | K025-28 | 7 | not_checked_on_imagery |
| 28 | R28-2120.0 | RIII 250m | not_checked_on_imagery, grade_differs_in_inset:R4 |
| 28 | R28-2126.0 | RI 250m | not_checked_on_imagery |
| 28 | R28-2145.0 | RIII 100m | not_checked_on_imagery |
| 28 | R28-2153.0.0 | RIII 350m | not_checked_on_imagery |
| 28 | R28-2153.0.1 | RIV 350m | not_checked_on_imagery |
| 28 | p2143 | dot | a dot nothing points to, at page 395, 764 pt |
