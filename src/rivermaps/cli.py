"""Unified CLI entrypoint for river-map-pipeline (`rivermaps <subcommand>`)."""
from __future__ import annotations

import argparse
from pathlib import Path

from . import catalog
from .features.merge_rivers import build_all_rivers
from .features.place import place_guide_features
from .georef.pipeline import georef_guide
from .qa.apply_reviews import apply_qa_reviews, write_qa_report
from .qa.invariants import run_invariants
from .qa.qgis_project import build_qgis_project
from .qa.render import render_channel_strips, render_rapid_cards
from .trace.channel import trace_guide_channel


def main() -> None:
    ap = argparse.ArgumentParser(prog="rivermaps", description="River map georeferencing & feature mapping CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("scan", help="Stage 0 technical scan across all PDFs in ALLMAPS_DIR")

    p_geo = sub.add_parser("georef", help="Stage 1 automated georeferencing + overlap & overlay checks")
    p_geo.add_argument("guide")
    p_geo.add_argument("--no-overlays", action="store_true")

    p_tr = sub.add_parser("trace", help="Stage 3 satellite + hydrography channel tracing (with ambiguity gaps)")
    p_tr.add_argument("guide")

    p_pl = sub.add_parser("place", help="Stage 4 exhaustive rapid/POI placement + 1 m LiDAR drop profiles")
    p_pl.add_argument("guide")
    p_pl.add_argument("--no-lidar", action="store_true")

    p_inv = sub.add_parser("check", help="Stage 5 Layer 1 automated invariants check")
    p_inv.add_argument("guide")

    p_ren = sub.add_parser("render-qa", help="Render fresh 1.5 km channel strips and 3-panel + LiDAR rapid cards")
    p_ren.add_argument("guide")
    p_ren.add_argument("--tag", default=None)
    p_ren.add_argument("--only", choices=["channel", "rapids", "both"], default="both")

    p_app = sub.add_parser("apply-qa", help="Apply blind QA JSON reviews into overrides/ and write qa_report.md")
    p_app.add_argument("guide")
    p_app.add_argument("--tag", required=True)

    p_qg = sub.add_parser("qgis", help="Build ready-to-open QGIS review project (.qgz)")
    p_qg.add_argument("guide")

    sub.add_parser("merge", help="Merge completed guides into per-river collections under rivers/")

    args = ap.parse_args()
    if args.cmd == "scan":
        catalog.main()
    elif args.cmd == "georef":
        georef_guide(args.guide, render_overlays=not args.no_overlays)
    elif args.cmd == "trace":
        trace_guide_channel(args.guide)
    elif args.cmd == "place":
        place_guide_features(args.guide, sample_lidar=not args.no_lidar)
    elif args.cmd == "check":
        run_invariants(args.guide)
    elif args.cmd == "render-qa":
        if args.only in ("channel", "both"):
            render_channel_strips(args.guide, run_tag=args.tag)
        if args.only in ("rapids", "both"):
            render_rapid_cards(args.guide, run_tag=args.tag)
    elif args.cmd == "apply-qa":
        apply_qa_reviews(args.guide, args.tag)
        write_qa_report(args.guide, [args.tag])
    elif args.cmd == "qgis":
        build_qgis_project(args.guide)
    elif args.cmd == "merge":
        build_all_rivers()


if __name__ == "__main__":
    main()
