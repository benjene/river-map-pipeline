"""Parallel Neon XHigh visual triage workflow (`run_workflow` script).

Usage (via Antigravity `run_workflow` tool):
  Args:
    {
      "guide_slugs": ["riviere-bonaventure-bernard-goutier-2021", ...],
      "batch_size": 5
    }

Renders lightweight page thumbnails for each guide into data_cache/triage/<slug>/,
then fans out parallel triage agents (using prompts/triage_agent.md) to emit
verified guides/<slug>/manifest.json files.
"""
import csv
import json
import subprocess
from pathlib import Path

REPO = Path("/home/psari/Documents/river-map-pipeline")
ALLMAPS = Path("/home/psari/Documents/MoisieMaps/AllMaps")
CACHE_TRIAGE = REPO / "data_cache" / "triage"
PROMPT_BASE = (REPO / "prompts" / "triage_agent.md").read_text(encoding="utf-8")

MANIFEST_SCHEMA = {
    "type": "object",
    "required": [
        "guide_slug",
        "map_family",
        "guide_kind",
        "page_roles",
        "nts_sheets",
        "datum_hint",
        "grid_color",
        "grid_spacing_m",
        "has_printed_grid_labels",
        "marks_burned_in",
        "has_km_markers",
        "named_landmarks",
        "special_quirks",
    ],
    "properties": {
        "guide_slug": {"type": "string"},
        "map_family": {"type": "string"},
        "guide_kind": {"type": "string"},
        "page_roles": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["page", "role"],
                "properties": {"page": {"type": "integer"}, "role": {"type": "string"}},
            },
        },
        "nts_sheets": {"type": "array", "items": {"type": "string"}},
        "datum_hint": {"type": "string"},
        "grid_color": {"type": "string"},
        "grid_spacing_m": {"type": ["integer", "null"]},
        "has_printed_grid_labels": {"type": "string"},
        "marks_burned_in": {"type": "boolean"},
        "has_km_markers": {"type": "boolean"},
        "km_direction": {"type": "string"},
        "survey_date": {"type": ["string", "null"]},
        "observed_flow_text": {"type": ["string", "null"]},
        "legend_summary": {"type": "string"},
        "named_landmarks": {"type": "array", "items": {"type": "string"}},
        "special_quirks": {"type": "array", "items": {"type": "string"}},
    },
}

phase("Prepare thumbnails and metadata")
with open(REPO / "catalog" / "corpus_scan.csv", encoding="utf-8") as f:
    scan_rows = {r["guide_slug"]: r for r in csv.DictReader(f)}

slugs = args.get("guide_slugs") or []
batch_size = int(args.get("batch_size", 6))
log(f"Triaging {len(slugs)} guides in batches of {batch_size}")

prepared = []
for slug in slugs:
    row = scan_rows[slug]
    pdf = ALLMAPS / row["file"]
    tdir = CACHE_TRIAGE / slug
    tdir.mkdir(parents=True, exist_ok=True)
    pages = int(row["pages"])
    # Pick representative pages: p1, p2, p3, mid, last-1, last (deduped)
    sample_pages = sorted({p for p in [1, 2, 3, max(1, pages // 2), max(1, pages - 1), pages] if 1 <= p <= pages})
    img_paths = []
    for p in sample_pages:
        out_png = tdir / f"p{p:03d}.png"
        if not out_png.exists():
            subprocess.run(
                ["pdftocairo", "-png", "-r", "85", "-f", str(p), "-l", str(p), "-singlefile", str(pdf), str(tdir / f"p{p:03d}")],
                check=False,
                capture_output=True,
            )
        if out_png.exists():
            img_paths.append(str(out_png))
    txt_excerpt = subprocess.run(
        ["pdftotext", "-f", "1", "-l", str(min(3, pages)), str(pdf), "-"],
        capture_output=True,
        text=True,
    ).stdout[:4000]
    prepared.append((slug, row, img_paths, txt_excerpt))

phase("Run parallel Neon XHigh triage agents")
results = []
for i in range(0, len(prepared), batch_size):
    chunk = prepared[i : i + batch_size]
    log(f"Batch {i // batch_size + 1}: {[c[0] for c in chunk]}")

    def make_prompt(item):
        slug, row, img_paths, txt_excerpt = item
        return (
            f"{PROMPT_BASE}\n\n"
            f"## Guide Under Triage: `{slug}`\n"
            f"Catalog & technical scan row:\n```json\n{json.dumps(row, ensure_ascii=False, indent=2)}\n```\n\n"
            f"Read these rendered sample page images using `read_file`:\n"
            + "\n".join(f"- `{p}`" for p in img_paths)
            + f"\n\nExtracted text from pages 1-3:\n```\n{txt_excerpt}\n```\n\n"
            f"Inspect the sample images carefully and call `finish` with the strict JSON manifest."
        )

    batch_out = await parallel(
        chunk,
        lambda item: agent(
            make_prompt(item),
            schema=MANIFEST_SCHEMA,
            role=f"Triage {item[0][:28]}",
            type_name="research",
        ),
    )
    for (slug, row, _, _), manifest in zip(chunk, batch_out):
        gdir = REPO / "guides" / slug
        gdir.mkdir(parents=True, exist_ok=True)
        manifest["catalog_row"] = row
        (gdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        results.append({"guide_slug": slug, "map_family": manifest["map_family"], "guide_kind": manifest["guide_kind"]})
        log(f"  {slug}: {manifest['map_family']} | {manifest['guide_kind']} | grid={manifest['grid_color']} | burned_in={manifest['marks_burned_in']}")

phase("Complete")
print(json.dumps(results, indent=2))
