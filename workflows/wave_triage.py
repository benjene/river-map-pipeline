"""Parallel Neon XHigh visual triage workflow (`run_workflow` script).

Usage (via Antigravity `run_workflow` tool):
  Args:
    {
      "guide_slugs": ["riviere-bonaventure-bernard-goutier-2021", ...],
      "batch_size": 8
    }

Renders numbered all-pages contact sheets + sample pages via `.venv/bin/python -m rivermaps.triage_prep`,
then fans out parallel Neon XHigh triage agents (prompts/triage_agent.md) to emit verified
`guides/<slug>/manifest.json` files.
"""
import csv
import json
import subprocess
from pathlib import Path

REPO = Path("/home/psari/Documents/river-map-pipeline")
VENV_PY = REPO / ".venv" / "bin" / "python"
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

phase("Prepare contact sheets and sample pages")
with open(REPO / "catalog" / "corpus_scan.csv", encoding="utf-8") as f:
    scan_rows = {r["guide_slug"]: r for r in csv.DictReader(f)}

slugs = args.get("guide_slugs") or []
batch_size = int(args.get("batch_size", 8))
log(f"Triaging {len(slugs)} guides in batches of {batch_size}")

prepared = []
for slug in slugs:
    row = scan_rows[slug]
    pdf = ALLMAPS / row["file"]
    proc = subprocess.run(
        [str(VENV_PY), "-m", "rivermaps.triage_prep", "--pdf", str(pdf), "--out-dir", str(CACHE_TRIAGE / slug)],
        capture_output=True,
        text=True,
        check=True,
    )
    prep = json.loads(proc.stdout)
    prepared.append((slug, row, prep["images"], prep["text_excerpt"]))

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
            f"Use `read_file` to inspect EVERY image below (`contact_sheet.jpg` shows all {row['pages']} pages numbered p1..p{row['pages']}; the others are high-res sample pages):\n"
            + "\n".join(f"- `{p}`" for p in img_paths)
            + f"\n\nExtracted text from pages 1-4:\n```\n{txt_excerpt}\n```\n\n"
            f"Assign a page_roles entry for EVERY page 1..{row['pages']}, then call `finish` with the strict JSON manifest."
        )

    batch_out = await parallel(
        chunk,
        lambda item: agent(
            make_prompt(item),
            schema=MANIFEST_SCHEMA,
            role=f"Triage {item[0][:28]}",
            type_name="self",
        ),
    )
    for (slug, row, _, _), manifest in zip(chunk, batch_out):
        gdir = REPO / "guides" / slug
        gdir.mkdir(parents=True, exist_ok=True)
        manifest["catalog_row"] = row
        (gdir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        n_sheets = sum(1 for pr in manifest["page_roles"] if pr["role"] == "river_sheet")
        results.append(
            {
                "guide_slug": slug,
                "map_family": manifest["map_family"],
                "guide_kind": manifest["guide_kind"],
                "river_sheets": n_sheets,
                "datum": manifest["datum_hint"],
                "grid": f"{manifest['grid_color']}/{manifest['grid_spacing_m']}m",
                "burned_in": manifest["marks_burned_in"],
            }
        )
        log(
            f"  {slug}: {manifest['map_family']} | {manifest['guide_kind']} | "
            f"sheets={n_sheets} | datum={manifest['datum_hint']} | grid={manifest['grid_color']}/{manifest['grid_spacing_m']}m | burned_in={manifest['marks_burned_in']}"
        )

phase("Complete")
print(json.dumps(results, indent=2))
