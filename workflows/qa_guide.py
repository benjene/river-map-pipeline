"""Parallel Blind Neon XHigh Visual QA Workflow (`run_workflow` script).

Usage (via Antigravity `run_workflow` tool):
  Args:
    {
      "guide_slug": "riviere-bonaventure-bernard-goutier-2021",
      "run_tag": "round1",
      "group_size": 12,
      "review_mode": "both"  # "channel" | "rapids" | "both"
    }

Renders fresh 1.5 km channel+gap strips and 3-panel + LiDAR rapid review cards,
then fans out **blind** Neon XHigh reviewer agents (zero knowledge of pipeline internals!)
to audit 100% of channel strips and 100% of rapids. Saves machine-readable reviews in
`data_cache/qa/<slug>/reviews_<run_tag>.json` and appends clean candidate overrides.
"""
import json
import subprocess
from pathlib import Path

REPO = Path("/home/psari/Documents/river-map-pipeline")
VENV_PY = REPO / ".venv" / "bin" / "python"
PROMPT_CH = (REPO / "prompts" / "qa_channel_reviewer.md").read_text(encoding="utf-8")
PROMPT_RAP = (REPO / "prompts" / "qa_rapid_reviewer.md").read_text(encoding="utf-8")

CH_GROUP_SCHEMA = {
    "type": "object",
    "required": ["group_id", "reviews"],
    "properties": {
        "group_id": {"type": "string"},
        "reviews": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["strip_id", "status", "findings"],
                "properties": {
                    "strip_id": {"type": "string"},
                    "status": {"type": "string", "enum": ["ok", "fix"]},
                    "findings": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["kind", "severity", "reason"],
                            "properties": {
                                "kind": {"type": "string", "enum": ["via", "insert_gap", "missing_feature", "note"]},
                                "severity": {"type": "string", "enum": ["high", "medium", "low"]},
                                "easting": {"type": ["number", "null"]},
                                "northing": {"type": ["number", "null"]},
                                "end_easting": {"type": ["number", "null"]},
                                "end_northing": {"type": ["number", "null"]},
                                "reason": {"type": "string"},
                            },
                        },
                    },
                },
            },
        },
    },
}

RAP_GROUP_SCHEMA = {
    "type": "object",
    "required": ["group_id", "reviews"],
    "properties": {
        "group_id": {"type": "string"},
        "reviews": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["rapid_id", "status", "reason"],
                "properties": {
                    "rapid_id": {"type": "string"},
                    "status": {"type": "string", "enum": ["ok", "move", "channel_fix", "arm_fix", "open"]},
                    "from_m": {"type": ["integer", "null"]},
                    "to_m": {"type": ["integer", "null"]},
                    "channel_via_utm": {
                        "type": ["array", "null"],
                        "items": {"type": "number"},
                        "minItems": 2,
                        "maxItems": 2,
                    },
                    "reason": {"type": "string"},
                },
            },
        },
    },
}

guide_slug = args["guide_slug"]
run_tag = args.get("run_tag", "round1")
group_size = int(args.get("group_size", 12))
review_mode = args.get("review_mode", "both")
agent_type = args.get("agent_type", "self")

qa_cache = REPO / "data_cache" / "qa" / guide_slug
qa_cache.mkdir(parents=True, exist_ok=True)

phase("Render fresh QA review pictures")
subprocess.run(
    [str(VENV_PY), "-m", "rivermaps.qa.render", "--guide", guide_slug, "--tag", run_tag, "--only", review_mode],
    check=True,
)

ch_reviews = []
rap_reviews = []

if review_mode in ("channel", "both"):
    phase("Blind Channel & Gap Visual QA (parallel Neon XHigh reviewers)")
    ch_idx = json.loads((qa_cache / "channel_strips" / run_tag / "index.json").read_text(encoding="utf-8"))
    strips = ch_idx["strips"]
    groups = [(f"ch_g{i // group_size + 1}", strips[i : i + group_size]) for i in range(0, len(strips), group_size)]
    log(f"Dispatching {len(groups)} blind channel reviewer groups covering {len(strips)} strips")

    def make_ch_prompt(grp):
        gid, items = grp
        listing = "\n".join(
            f"- `{it['strip_id']}` (km {it['km_start']}–{it['km_end']}, TL=({it['tl_utm'][0]},{it['tl_utm'][1]}), {it['m_per_px']} m/px): `{it['path']}`"
            for it in items
        )
        return (
            f"{PROMPT_CH}\n\n"
            f"## Review Group `{gid}` (`{guide_slug}`, EPSG:{ch_idx['epsg']})\n"
            f"Inspect EVERY paired strip image below using `read_file`:\n{listing}\n\n"
            f"Return one entry in `reviews` for EVERY strip_id above via `finish`."
        )

    out_groups = await parallel(
        groups,
        lambda grp: agent(make_ch_prompt(grp), schema=CH_GROUP_SCHEMA, role=f"Blind QA {grp[0]}", type_name=agent_type),
    )
    for g in out_groups:
        ch_reviews.extend(g["reviews"])
    n_ok = sum(1 for r in ch_reviews if r["status"] == "ok")
    n_fix = sum(1 for r in ch_reviews if r["status"] == "fix")
    log(f"Channel QA complete: {n_ok} ok, {n_fix} fix out of {len(ch_reviews)} strips")

if review_mode in ("rapids", "both"):
    phase("Blind Rapid & Feature Visual QA (parallel Neon XHigh reviewers)")
    rap_idx = json.loads((qa_cache / "rapid_cards" / run_tag / "index.json").read_text(encoding="utf-8"))
    cards = rap_idx["cards"]
    groups = [(f"rap_g{i // group_size + 1}", cards[i : i + group_size]) for i in range(0, len(cards), group_size)]
    log(f"Dispatching {len(groups)} blind rapid reviewer groups covering {len(cards)} rapid cards")

    def make_rap_prompt(grp):
        gid, items = grp
        listing = "\n".join(
            f"- `{it['rapid_id']}` (s{it['sheet']:02d}, {it['grade']}, rel={it['channel_relation']}): `{it['path']}`"
            for it in items
        )
        return (
            f"{PROMPT_RAP}\n\n"
            f"## Review Group `{gid}` (`{guide_slug}`, EPSG:{rap_idx['epsg']})\n"
            f"Inspect EVERY 3-panel + LiDAR elevation card below using `read_file`:\n{listing}\n\n"
            f"Return one entry in `reviews` for EVERY rapid_id above via `finish`."
        )

    out_groups = await parallel(
        groups,
        lambda grp: agent(make_rap_prompt(grp), schema=RAP_GROUP_SCHEMA, role=f"Blind QA {grp[0]}", type_name=agent_type),
    )
    for g in out_groups:
        rap_reviews.extend(g["reviews"])
    by_st = {}
    for r in rap_reviews:
        by_st[r["status"]] = by_st.get(r["status"], 0) + 1
    log(f"Rapid QA complete ({len(rap_reviews)} cards): {by_st}")

result = {
    "guide_slug": guide_slug,
    "run_tag": run_tag,
    "channel_reviews": ch_reviews,
    "rapid_reviews": rap_reviews,
}
out_json = qa_cache / f"reviews_{run_tag}.json"
out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"saved": str(out_json), "channel_n": len(ch_reviews), "rapid_n": len(rap_reviews)}, indent=2))
