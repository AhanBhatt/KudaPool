"""Generate a standalone replay of measured KudaPool benchmark runs."""

import argparse
from base64 import b64encode
import gzip
import json
from pathlib import Path
from statistics import median

TEMPLATE = Path(__file__).with_name("report_template.html")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def records(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def sample_steps(rows, requests, limit=180):
    if len(rows) <= limit:
        return rows
    keep = {round(i * (len(rows) - 1) / (limit - 1)) for i in range(limit)}
    keep.update(i for i, step in enumerate(rows) if step["preempted"])
    for r in requests:
        if r["status"] == "cancelled":
            keep.add(min(range(len(rows)), key=lambda i: abs(rows[i]["end_ns"] - r["completed_ns"])))
    return [rows[i] for i in sorted(keep)]


def collapse_map(regions):
    groups = []
    for region in regions:
        row = dict(region)
        if (groups and groups[-1]["category"] == row["category"] and
                groups[-1]["offset_bytes"] + groups[-1]["aligned_bytes"] == row["offset_bytes"]):
            group = groups[-1]
            group["aligned_bytes"] += row["aligned_bytes"]
            group["payload_bytes"] += row["payload_bytes"]
            group["names"].append(row["name"])
        else:
            row["names"] = [row.pop("name")]
            groups.append(row)
    return groups


def run_data(root, profile_mode=None):
    if profile_mode:
        capture = load(root / f"{profile_mode}-profile.json")
        summary, env = capture["measured"], capture["environment"]
        summary.update(run_id=f"profile-{profile_mode}", mode=profile_mode)
        env["settings"] = {"kv_mib": env["plan"]["kv"]["reserved_bytes"] // (1 << 20)}
        prefix = profile_mode + "-"
    else:
        summary = load(root / "summary.json")
        env = load(root / "environment.json")
        prefix = ""
    rows = records(root / (prefix + "steps.jsonl"))
    requests = records(root / (prefix + "requests.jsonl"))
    if not rows or not requests:
        raise ValueError(f"{root.name} has no measured steps or requests")
    actual = sum(r["status"] == "completed" for r in requests)
    if actual != summary["completed"]:
        raise ValueError(f"{root.name} summary disagrees with its requests")
    deltas = {
        kind: {category: sum(row["copies"][kind][category] for row in rows)
               for category in rows[0]["copies"][kind]}
        for kind in ("h2d_bytes", "d2h_bytes", "d2d_bytes")
    }
    orig = env["load_stats"]
    arena_categories = [sum(r["aligned_bytes"] for r in env["arena_map"]),
                       sum(r["payload_bytes"] for r in env["arena_map"])]
    if arena_categories != [orig["live_aligned_bytes"], orig["live_payload_bytes"]]:
        raise ValueError(f"{root.name} arena map and ledger disagree")
    return {
        "summary": summary, "transfers": deltas,
        "steps": sample_steps(rows, requests), "requests": requests,
        "setup": {k: orig[k] for k in ("arena_reserved_bytes", "live_payload_bytes",
                  "live_aligned_bytes", "free_bytes", "largest_free_span_bytes", "h2d_bytes")},
        "map": collapse_map(env["arena_map"]), "settings": env["settings"],
        "backend": {"device": env["backend"]["device"], "backend": env["backend"]["backend"],
                    "driver": env["backend"]["nvidia_driver"],
                    "compute_capability": env["backend"]["compute_capability"]},
        "kv": env["plan"]["kv"], "startup": env["startup"],
        "gpu_before": env.get("gpu_before"), "gpu_after": env.get("gpu_after"),
        "cold_load_ns": env["cold_load_ns"], "raw_directory": "profiles" if profile_mode else root.name,
        "profiled": bool(profile_mode),
    }


def natural_metrics(runs):
    modes = {}
    for mode in ("eager", "resident"):
        observed = [r["summary"] for r in runs
                    if r["summary"]["run_id"].startswith("natural-") and r["summary"]["mode"] == mode]
        valid = len(observed) == 3 and all(r["valid_main_comparison"] for r in observed)
        tails = [r["ttft_p95_ns"] for r in observed if r["ttft_p95_ns"] is not None]
        modes[mode] = {
            "runs": len(observed), "primary_valid": valid,
            "per_run": observed,
            "median_run_p95_ns": median(tails) if valid else None,
            "range_run_p95_ns": [min(tails), max(tails)] if tails else None,
        }
    return modes


def main(argv):
    parser = argparse.ArgumentParser(prog="python -m kudapool report", description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--additional-results", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile-results", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--demo", action="store_true", help="show the recorded profiler and pressure replays")
    args = parser.parse_args(argv)
    lookup = {}
    for source in [args.results, *args.additional_results]:
        for path in sorted(source.glob("*/summary.json")):
            if "-previous-" not in path.parent.name:
                lookup.setdefault(path.parent.name, path.parent)
    runs = [run_data(path) for name, path in sorted(lookup.items()) if name != "calibration-eager"]
    if args.profile_results:
        runs += [run_data(args.profile_results, mode) for mode in ("eager", "resident")]
    natural = natural_metrics(runs)
    complete = (
        sum(r["summary"]["run_id"].startswith("shape-") for r in runs) == 12 and
        sum(r["summary"]["run_id"].startswith("natural-") for r in runs) == 6 and
        sum(r["summary"]["run_id"].startswith("pressure-") for r in runs) == 6
    )
    if not runs or (not complete and not args.allow_partial and not args.demo):
        parser.error("the locked matrix is incomplete. Use --allow-partial only for a preview")
    calibration_file = args.results / "calibration.json"
    oracle_file = Path(__file__).parent / "results/qwen/qwen_correctness.json"
    profiler_file = (args.profile_results or args.results) / "nsight_summary.json"
    data = {
        "runs": runs, "natural": natural, "complete": complete,
        "demo": args.demo,
        "calibration": load(calibration_file) if calibration_file.exists() else None,
        "oracle": load(oracle_file) if oracle_file.exists() else None,
        "profiler": load(profiler_file) if profiler_file.exists() else None,
    }
    encoded = b64encode(gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0)).decode()
    destination = args.output
    destination.parent.mkdir(parents=True, exist_ok=True)
    page = TEMPLATE.read_text(encoding="utf-8").replace("%%KUDAPOOL_RECORDS%%", encoded)
    destination.write_text(page, encoding="utf-8")
    write = destination.with_name("summary.json")
    write.write_text(json.dumps({
        "complete": complete, "natural": natural,
        "runs": [r["summary"] for r in runs],
    }, indent=2) + "\n", encoding="utf-8")
    print(destination)
    return 0
