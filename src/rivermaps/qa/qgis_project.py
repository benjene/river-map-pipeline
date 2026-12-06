"""Build a ready-to-open QGIS review project (`.qgz`) for any processed river guide.

Run with:
  QT_QPA_PLATFORM=offscreen .venv/bin/python -m rivermaps.qa.qgis_project --guide <slug>

Loads ESRI World Imagery basemap, warped GeoTIFF sheets (grouped, 55% opacity),
confirmed channel segments (cyan), explicit route_gaps (dashed yellow), rapids
(magenta/red labelled with grade + length), portages, camps, access points, km markers, and POIs.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from ..config import GUIDES_DIR, get_cache_dir


def build_qgis_project(guide_slug: str) -> Path:
    from qgis.core import (
        QgsApplication,
        QgsCoordinateReferenceSystem,
        QgsFillSymbol,
        QgsLineSymbol,
        QgsMarkerSymbol,
        QgsPalLayerSettings,
        QgsProject,
        QgsRasterLayer,
        QgsSingleSymbolRenderer,
        QgsTextBufferSettings,
        QgsTextFormat,
        QgsVectorLayer,
        QgsVectorLayerSimpleLabeling,
    )
    from qgis.PyQt.QtGui import QColor, QFont

    app = QgsApplication([], False)
    app.initQgis()
    try:
        proj = QgsProject.instance()
        proj.clear()
        proj.setCrs(QgsCoordinateReferenceSystem("EPSG:3857"))
        root = proj.layerTreeRoot()

        gdir = GUIDES_DIR / guide_slug
        out_dir = gdir / "outputs"
        georef_cache = get_cache_dir() / "georef" / guide_slug

        def add_labels(layer, field: str, color=(20, 20, 20), size=9):
            fmt = QgsTextFormat()
            fmt.setFont(QFont("DejaVu Sans", size))
            fmt.setSize(size)
            fmt.setColor(QColor(*color))
            buf = QgsTextBufferSettings()
            buf.setEnabled(True)
            buf.setSize(1.0)
            buf.setColor(QColor(255, 255, 255))
            fmt.setBuffer(buf)
            pal = QgsPalLayerSettings()
            pal.fieldName = field
            pal.isExpression = False
            pal.setFormat(fmt)
            layer.setLabeling(QgsVectorLayerSimpleLabeling(pal))
            layer.setLabelsEnabled(True)

        feat_grp = root.addGroup(f"{guide_slug} features")

        # Vector layers (top-down draw order)
        specs = [
            ("rapids.geojson", "Rapids", "line", {"color": "225,20,180", "line_width": "1.2"}, "grade"),
            ("portages.geojson", "Portages", "line", {"color": "240,120,0", "line_width": "1.0", "line_style": "dash"}, "length_m"),
            ("camps.geojson", "Camps", "point", {"name": "triangle", "color": "30,160,50", "size": "3.5"}, "code"),
            ("access_points.geojson", "Access Points", "point", {"name": "square", "color": "30,100,230", "size": "3.5"}, "name"),
            ("km_markers.geojson", "km Markers", "point", {"name": "circle", "color": "140,60,210", "size": "3.0"}, "km"),
            ("pois.geojson", "POIs & Hazards", "point", {"name": "diamond", "color": "220,160,0", "size": "3.0"}, "label"),
            ("route_gaps.geojson", "Route Gaps (Unclear / Alternate)", "line", {"color": "255,220,0", "line_width": "1.4", "line_style": "dot"}, "reason"),
            ("channel.geojson", "Channel (Confirmed Route)", "line", {"color": "0,220,255", "line_width": "1.0"}, None),
            ("sheets.geojson", "Sheet Frames", "poly", {"color": "0,0,0,0", "outline_color": "255,255,0", "outline_width": "0.5"}, "sheet"),
        ]
        for fname, title, kind, props, lbl_field in specs:
            p = out_dir / fname
            if not p.exists():
                continue
            vl = QgsVectorLayer(str(p), title, "ogr")
            if not vl.isValid():
                continue
            if kind == "line":
                vl.setRenderer(QgsSingleSymbolRenderer(QgsLineSymbol.createSimple(props)))
            elif kind == "point":
                vl.setRenderer(QgsSingleSymbolRenderer(QgsMarkerSymbol.createSimple(props)))
            elif kind == "poly":
                vl.setRenderer(QgsSingleSymbolRenderer(QgsFillSymbol.createSimple(props)))
            if lbl_field and vl.fields().indexOf(lbl_field) >= 0:
                add_labels(vl, lbl_field)
            proj.addMapLayer(vl, False)
            node = feat_grp.addLayer(vl)
            if fname == "sheets.geojson":
                node.setItemVisibilityChecked(False)

        # Warped GeoTIFF sheets (grouped, 55% opacity, toggled off by default so imagery shines)
        tifs = sorted(georef_cache.glob("sheet*.tif"))
        if tifs:
            sh_grp = root.addGroup("Georeferenced Sheets (55% opacity)")
            for tif in tifs:
                rl = QgsRasterLayer(str(tif), tif.stem)
                if rl.isValid():
                    rl.renderer().setOpacity(0.55)
                    proj.addMapLayer(rl, False)
                    sh_grp.addLayer(rl)
            sh_grp.setItemVisibilityChecked(False)

        # ESRI World Imagery basemap
        esri_uri = "type=xyz&url=https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/%7Bz%7D/%7By%7D/%7Bx%7D&zmax=18&zmin=0"
        base = QgsRasterLayer(esri_uri, "ESRI World Imagery", "wms")
        if base.isValid():
            proj.addMapLayer(base, False)
            root.addLayer(base)

        out_qgz = get_cache_dir() / "qgis" / f"{guide_slug}_review.qgz"
        out_qgz.parent.mkdir(parents=True, exist_ok=True)
        proj.write(str(out_qgz))
        print(f"Wrote QGIS review project -> {out_qgz}")
        return out_qgz
    finally:
        app.exitQgis()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--guide", required=True)
    args = ap.parse_args()
    build_qgis_project(args.guide)


if __name__ == "__main__":
    main()
