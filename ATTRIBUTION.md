# Attribution & Data Licensing

## Source River Map Guides
The source river paddling map guides processed by this pipeline originate from **[Cartes Plein Air](https://cartespleinair.org/)** and their individual volunteer authors (Charles Leduc, André Faubert, Roger Gagnon, Bernard Goutier, Lester Kovac, Pierre Clermont, Nicolas Boisclair, Martin Labelle, Guy Doré, Nunavik Parks, SEPAQ, COBARIC, regional MRCs, and many other paddlers and clubs).

Every generated feature carries exact source provenance (`guide_slug`, `source_url`, `author`, `year`, and `survey_flow` where recorded). Raw source PDFs are **not** stored in this repository; users should obtain them directly from the source URLs recorded in `catalog/index.csv` and respect each guide's distribution notices.

## Government Geospatial Reference Data
- **Canada Toporama / National Hydro Network (NHN) / CanVec / HRDEM / CGNDB:** Contains information licensed under the [Open Government Licence – Canada](https://open.canada.ca/en/open-government-licence-canada), Natural Resources Canada.
- **Quebec GRHQ (Géobase du réseau hydrographique du Québec), 1 m LiDAR MNT, Commission de toponymie & MFFP Orthophotos:** Contains data provided by the Gouvernement du Québec via [Données Québec](https://www.donneesquebec.ca/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **ArcticDEM:** Provided by the Polar Geospatial Center under NSF-OPP awards 1043681, 1559691, and 1542736 (University of Minnesota).

## Satellite Imagery
Public ESRI World Imagery tiles are used strictly as a local, non-redistributed visual reference and inference cache (`data_cache/sat/esri/`). Satellite imagery tiles are never committed to Git or redistributed.

## Pipeline Code & Methodology
All scripts, methodology documentation, prompt templates, notebooks, and derived geometric data created in this repository are maintained for open paddling safety, reproducibility, and collaborative improvement.
