"""Parallel Neon XHigh Stage 2 annotation extraction + Georef visual QA workflow.

Usage (via Antigravity `run_workflow` tool):
  Args:
    {
      "guide_slug": "riviere-bonaventure-bernard-goutier-2021",
      "batch_size": 7
    }

Phase 1: Blind Georef Visual Verification (`prompts/georef_agent.md` Mode C) on every
         `sheetNN_overlay.jpg` rendered over satellite + cyan Toporama hydrography.
Phase 2: Prepare crisp north-up UTM-gridded annotation tiles (`rivermaps.extract.tile_prep`).
Phase 3: Fan out parallel Neon XHigh Extractor Agents (1 per sheet) reading the UTM-gridded
         tiles + PDF text hints + guide legend to emit canonical `guides/<slug>/annotations.json`.
"""
import json
import subprocess
import sys
from pathlib import Path

REPO = Path("/home/psari/Documents/river-map-pipeline")
VENV_PY = REPO / ".venv" / "bin" / "python"
CACHE_GEOREF = REPO / "data_cache" / "georef"
PROMPT_GEOREF = (REPO / "prompts" / "georef_agent.md").read_text(encoding="utf-8")
PROMPT_EXTRACT = (REPO / "prompts" / "map_extractor_agent.md").read_text(encoding="utf-8")

GEOREF_QA_SCHEMA = {
    "type": "object",
    "required": ["sheet", "status", "estimated_offset_m", "issue_code", "notes"],
    "properties": {
        "sheet": {"type": "integer"},
        "status": {"type": "string", "enum": ["pass", "fail", "warn"]},
        "estimated_offset_m": {"type": "number"},
        "issue_code": {"type": "string"},
        "notes": {"type": "string"},
    },
}

PT = {
    "type": "array",
    "items": {"type": "number"},
    "minItems": 2,
    "maxItems": 2,
}

SHEET_EXTRACT_SCHEMA = {
    "type": "object",
    "required": ["sheet", "rapids", "km_markers", "camps", "portages", "access_points", "pois_hazards", "sheet_notes"],
    "properties": {
        "sheet": {"type": "integer"},
        "rapids": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["raw_label", "grade", "leader_pts_utm", "hatch_pts_utm"],
                "properties": {
                    "raw_label": {"type": "string"},
                    "grade": {"type": "string"},
                    "labelled_length_m": {"type": ["number", "null"]},
                    "leader_pts_utm": {"type": "array", "items": PT},
                    "hatch_pts_utm": {"type": "array", "items": PT},
                    "center_utm": PT,
                    "is_alternate_arm": {"type": "boolean"},
                    "bank_notes": {"type": "string"},
                },
            },
        },
        "km_markers": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["km", "pt_utm"],
                "properties": {"km": {"type": "number"}, "pt_utm": PT},
            },
        },
        "camps": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["code", "pt_utm"],
                "properties": {
                    "code": {"type": "string"},
                    "pt_utm": PT,
                    "notes": {"type": "string"},
                },
            },
        },
        "portages": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["start_utm"],
                "properties": {
                    "length_m": {"type": ["number", "null"]},
                    "bank": {"type": "string"},
                    "start_utm": PT,
                    "end_utm": PT,
                    "trail_pts_utm": {"type": "array", "items": PT},
                    "notes": {"type": "string"},
                },
            },
        },
        "access_points": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["kind", "name", "pt_utm"],
                "properties": {
                    "kind": {"type": "string"},
                    "name": {"type": "string"},
                    "pt_utm": PT,
                    "notes": {"type": "string"},
                },
            },
        },
        "pois_hazards": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["kind", "label", "pt_utm"],
                "properties": {
                    "kind": {"type": "string"},
                    "label": {"type": "string"},
                    "pt_utm": PT,
                    "notes": {"type": "string"},
                },
            },
        },
        "route_arrows": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["pt_utm"],
                "properties": {"pt_utm": PT, "direction_deg": {"type": ["number", "null"]}},
            },
        },
        "sheet_notes": {"type": "string"},
    },
}

guide_slug = args["guide_slug"]
batch_size = int(args.get("batch_size", 7))
agent_type = args.get("agent_type", "self")
skip_georef_qa = bool(args.get("skip_georef_qa", False))
gdir = REPO / "guides" / guide_slug
manifest = json.loads((gdir / "manifest.json").read_text(encoding="utf-8"))
sheet_jsons = sorted((gdir / "georef").glob("sheet*.json"))
sheets = [int(p.stem.replace("sheet", "")) for p in sheet_jsons]

phase("Phase 1: Parallel Blind Visual Georef Verification")
vqa_path = gdir / "georef" / "visual_qa.json"
if skip_georef_qa and vqa_path.exists():
    georef_qa = json.loads(vqa_path.read_text(encoding="utf-8"))
    log(f"Reusing existing visual_qa.json ({len(georef_qa)} sheets)")
else:
    verify_items = []
    for s in sheets:
        ov = CACHE_GEOREF / guide_slug / "verify" / f"sheet{s:02d}_overlay.jpg"
        if ov.exists():
            verify_items.append((s, str(ov)))

    georef_qa = []
    for i in range(0, len(verify_items), batch_size):
        chunk = verify_items[i : i + batch_size]
        out = await parallel(
            chunk,
            lambda item: agent(
                f"{PROMPT_GEOREF}\n\n"
                f"## Task: Mode C (`verify_overlay`) for `{guide_slug}` sheet {item[0]:02d}\n"
                f"Read `{item[1]}` with `read_file`. Inspect all corners and center: do the warped topo river, "
                f"tributaries, lakes, and roads align cleanly with the satellite imagery and bright cyan Toporama hydrography? "
                f"Call `finish` with strict JSON (`sheet={item[0]}`).",
                schema=GEOREF_QA_SCHEMA,
                role=f"Verify georef s{item[0]:02d}",
                type_name=agent_type,
            ),
        )
        georef_qa.extend(out)
        for r in out:
            log(f"  Georef QA s{r['sheet']:02d}: {r['status']} (~{r['estimated_offset_m']}m, {r['issue_code']}) - {r['notes'][:90]}")

    vqa_path.write_text(json.dumps(georef_qa, indent=2) + "\n", encoding="utf-8")
failed_georef = [r for r in georef_qa if r["status"] == "fail"]
if failed_georef:
    log(f"WARNING: {len(failed_georef)} sheet(s) failed visual georef QA: {[r['sheet'] for r in failed_georef]}")

phase("Phase 2: Prepare UTM-gridded Extraction Tiles")
proc = subprocess.run(
    [str(VENV_PY), "-m", "rivermaps.extract.tile_prep", "--guide", guide_slug],
    capture_output=True,
    text=True,
    check=True,
)
sheets_prep = json.loads(proc.stdout)
log(f"Prepared extraction tiles for {len(sheets_prep)} sheets ({sum(len(sp['tiles']) for sp in sheets_prep)} tiles total)")

# Extract narrative text from intro pages for context
pdf_path = Path("/home/psari/Documents/MoisieMaps/AllMaps") / manifest["catalog_row"]["file"]
narrative_pages = [pr["page"] for pr in manifest["page_roles"] if pr["role"] in ("narrative_text", "legend")][:3]
narrative_txt = ""
if narrative_pages:
    tproc = subprocess.run(
        ["pdftotext", "-f", str(min(narrative_pages)), "-l", str(max(narrative_pages)), str(pdf_path), "-"],
        capture_output=True,
        text=True,
    )
    narrative_txt = tproc.stdout[:3500]

phase("Phase 3: Parallel Neon XHigh Annotation Extraction (1 agent per sheet)")
sheet_extractions = []
for i in range(0, len(sheets_prep), batch_size):
    chunk = sheets_prep[i : i + batch_size]
    log(f"Extracting sheets {[sp['sheet'] for sp in chunk]}")

    def make_extract_prompt(sp):
        s = sp["sheet"]
        tile_lines = "\n".join(
            f"- `{t['path']}` (UTM EPSG:{t['epsg']} bbox E {t['bbox_utm'][0]:.0f}..{t['bbox_utm'][2]:.0f}, N {t['bbox_utm'][1]:.0f}..{t['bbox_utm'][3]:.0f})"
            for t in sp["tiles"]
        )
        hints_json = json.dumps(sp["text_hints"][:80], ensure_ascii=False)
        return (
            f"{PROMPT_EXTRACT}\n\n"
            f"## Sheet Under Extraction: `{guide_slug}` — Sheet {s:02d} (PDF page {sp['page']}, EPSG:{sp['epsg']} / UTM Zone {sp['utm_zone']}N)\n\n"
            f"### Guide Legend Summary:\n{manifest.get('legend_summary', 'Standard Cartes Plein Air conventions')}\n\n"
            f"### Guide Narrative Context (excerpt):\n```\n{narrative_txt[:1500]}\n```\n\n"
            f"### PDF Text-Layer Hints on this sheet (exact text + UTM center of text box, NOT necessarily the river point—trace leaders to the river!):\n```json\n{hints_json}\n```\n\n"
            f"### North-Up UTM-Gridded Map Tiles (inspect EVERY tile with `read_file`):\n{tile_lines}\n\n"
            f"### Important Reminders:\n"
            f"- Ignore the heavy black inter-sheet overlap bar across the river (it is NOT a rapid/dam).\n"
            f"- For EVERY rapid/swift/ledge/fall (`EV`, `RI`..`RVI`, `SII`..`SVI`, `C`, `Chute`, `K`, `Suite de ...`), read BOTH the leader endpoints AND the start/end of cross-river hatch ticks directly along the river using the printed UTM coordinate grid ticks (every 500 m, fine ticks 100 m)!\n"
            f"- Extract ALL rapids/features even on alternate island arms or side channels (set `is_alternate_arm: true` if off the primary arm).\n"
            f"- Extract ALL purple km circles (exact river dot location in `pt_utm`), ALL campsites (tent icons + codes like `3C`, `GA`, `GB`, `GC`), ALL portages, ALL access points (`Mise à l'eau`, `Sortie`, bridges), and ALL hazards/POIs (`embâcles`, `cabins`, `tributaries`, notes).\n"
            f"- Call `finish` with strict JSON (`sheet={s}`)."
        )

    out = await parallel(
        chunk,
        lambda sp: agent(
            make_extract_prompt(sp),
            schema=SHEET_EXTRACT_SCHEMA,
            role=f"Extract s{sp['sheet']:02d}",
            type_name=agent_type,
        ),
    )
    sheet_extractions.extend(out)
    for r in out:
        log(
            f"  Extracted s{r['sheet']:02d}: rapids={len(r['rapids'])}, km={len(r['km_markers'])}, "
            f"camps={len(r['camps'])}, portages={len(r['portages'])}, access={len(r['access_points'])}, pois={len(r['pois_hazards'])}"
        )

phase("Phase 4: Reconcile & Save Canonical annotations.json")
raw_path = REPO / "data_cache" / "extract_tiles" / guide_slug / "raw_sheet_extractions.json"
raw_path.write_text(json.dumps(sheet_extractions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

epsg = int(sheets_prep[0]["epsg"])
merge_script = f"""
import json, sys
sys.path.insert(0, str({repr(str(REPO / 'src'))}))
from rivermaps.extract.reconcile import merge_sheet_annotations
raw = json.loads(open({repr(str(raw_path))}).read())
merged = merge_sheet_annotations(raw, {repr(guide_slug)}, {epsg})
open({repr(str(gdir / 'annotations.json'))}, 'w').write(json.dumps(merged, ensure_ascii=False, indent=2) + '\\n')
print(json.dumps(merged['counts']))
"""
mproc = subprocess.run([str(VENV_PY), "-c", merge_script], capture_output=True, text=True, check=True)
log(f"Saved {gdir / 'annotations.json'} -> counts: {mproc.stdout.strip()}")
print(json.dumps({"georef_qa": georef_qa, "merged_counts": json.loads(mproc.stdout.strip())}, indent=2))
