"""Verify locked run coverage, raw metrics, transfer boundaries and pressure outputs."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

from . import backend
from .bench import arrival_trace, percentile, value_range, write_json
from .plan import CONFIG
from .report import load, records

MODES = ("eager", "resident")
SHAPES = [(p, n) for p in (128, 512, 1536) for n in (1, 4)]
SEEDS = (7, 17, 27)
POOLS = (12, 48, 192)
CASES = ("finish", "cancel")
PROTECTED = ("weights", "kv", "workspace")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def audit_run(root, contract):
    s = load(root / "summary.json")
    env = load(root / "environment.json")
    request_rows = records(root / "requests.jsonl")
    steps = records(root / "steps.jsonl")
    allocations = records(root / "allocations.jsonl")
    requests = {r["id"]: r for r in request_rows}

    def check(ok, metric):
        require(ok, f"{root.name}: {metric}")

    check(s["run_id"] == root.name and s["finished"], "invalid final summary")
    check(len(requests) == len(request_rows) == s["offered"], "missing or duplicated request rows")
    check(len(steps) == len(allocations) == s["steps"], "missing step or allocation rows")
    identity = env["backend"]
    check(identity["backend"] == "cuda-host" and identity["device"] == backend.GPU and
          identity["compute_capability"] == [12, 0] and identity["links_libcuda"] and
          not identity["contains_ku_symbols"] and identity["project_commit"] == contract["project_commit"],
          "incorrect device or source provenance")
    settings = contract["settings"].copy()
    if root.name.startswith("pressure-"):
        settings["kv_mib"] = int(root.name.split("-")[1])
    check(env["settings"] == settings and s["mode"] == env["mode"], "run settings changed")
    warm = 4 if root.name.startswith("shape-") else 0 if root.name.startswith("pressure-") else 8
    check(s["warmup"]["offered"] == s["warmup"]["completed"] == warm, "excluded warm-up count")

    ledger = env["load_stats"]
    arenas = sorted(env["arena_map"], key=lambda region: region["offset_bytes"])
    end = 0
    for region in arenas:
        start = region["offset_bytes"]
        check(start % 256 == 0 and start >= end, "misaligned or overlapping arena allocations")
        end = start + region["aligned_bytes"]
    check(ledger["suballocation_count"] == len(arenas) == 293 and
          ledger["device_allocation_count"] == 1 and
          sum(x["aligned_bytes"] for x in arenas) == ledger["live_aligned_bytes"] and
          sum(x["payload_bytes"] for x in arenas) == ledger["live_payload_bytes"] and
          ledger["live_aligned_bytes"] + ledger["free_bytes"] == ledger["arena_reserved_bytes"] and
          end <= ledger["arena_reserved_bytes"] and
          env["startup"]["device_free_before_reserve"] >= ledger["arena_reserved_bytes"] + (512 << 20),
          "startup reservation and allocation census disagreed")
    completed = [r for r in request_rows if r["status"] == "completed"]
    counts = {"completed": "completed", "cancelled": "cancelled", "rejected": "rejected", "timeouts": "timeout"}
    check(all(r["status"] in counts.values() for r in request_rows), "unexpected request status")
    for field, status in counts.items():
        check(s[field] == sum(r["status"] == status for r in request_rows), f"{field} count")
    check(s["valid_main_comparison"] == (s["offered"] == s["completed"]), "incorrect comparison status")
    for r in request_rows:
        check(r["generated_tokens"] == len(r["generated_ids"]) == len(r["token_ns"]), "token census")
        check(r["latency_ns"] == r["completed_ns"] - r["arrival_ns"], "request latency")
        check(r["ttft_ns"] == (r["token_ns"][0] - r["arrival_ns"] if r["token_ns"] else None), "request TTFT")
        check(r["inter_token_ns"] == [b - a for a, b in zip(r["token_ns"], r["token_ns"][1:])],
              "inter-token intervals")
    for field in ("generated_tokens", "preemptions", "recomputed_tokens"):
        check(s[field] == sum(r[field] for r in request_rows), f"{field} total")
    for field in ("ttft", "latency"):
        sample = [r[field + "_ns"] for r in completed]
        for label, expected in (("p50", percentile(sample, .5)), ("p95", percentile(sample, .95)),
                                ("range", value_range(sample))):
            check(s[f"{field}_{label}_ns"] == expected, f"{field} {label}")
    end_ns = max(r["completed_ns"] for r in request_rows)
    # The saved run clock ends after the last request record is written. The
    # measured duration was captured separately from the final token timestamp.
    clock = s["elapsed_s"]
    check(end_ns <= round(clock * 1e9), "run clock ended before a completion")
    for field in ("completed", "generated_tokens"):
        check(s[field + "_per_s"] == s[field] / clock, f"{field} per second")
    check(s["step_p50_ns"] == percentile([step["host_elapsed_ns"] for step in steps], .5),
          "step median")

    h2d = {c: 0 for c in steps[0]["copies"]["h2d_bytes"]}
    d2h = h2d.copy()
    for step, alloc in zip(steps, allocations, strict=True):
        m = step["memory"]
        check(0 <= step["cuda_event_ms"] and math.isfinite(step["cuda_event_ms"]), "bad CUDA event time")
        check(m["device_allocation_count"] == 1 and m["cpu_fallback_count"] == 0, "strict CUDA arena")
        check(step["step"] == alloc["step"] and m["live_aligned_bytes"] == alloc["live_aligned_bytes"],
              "allocation ledger disagrees with step")
        check(m["arena_reserved_bytes"] == env["plan"]["arena_reserved_bytes"] and
              m["live_aligned_bytes"] == env["plan"]["required_reserved_payload_and_alignment_bytes"] and
              0 <= m["logical_kv_used_bytes"] <= m["kv_reserved_bytes"], "live memory exceeded its budget")
        for category in h2d:
            h2d[category] += step["copies"]["h2d_bytes"][category]
            d2h[category] += step["copies"]["d2h_bytes"][category]
        if s["mode"] == "resident":
            # Every scheduled row returns a token candidate. The scheduler
            # discards candidates during chunked prefill and recomputation.
            check(step["copies"]["d2h_bytes"]["metadata"] == 4 * len(step["requests"]),
                  "non-token resident downloads")
    if s["mode"] == "resident":
        check(all(h2d[c] == d2h[c] == 0 for c in PROTECTED), "protected tensors crossed the host boundary")
    schedule = [(step["rows"], step["requests"]) for step in steps]
    return {"summary": s, "requests": requests, "h2d_bytes": h2d, "d2h_bytes": d2h,
            "module_sha256": identity["module_sha256"],
            "schedule_sha256": sha256(json.dumps(schedule, sort_keys=True).encode()).hexdigest(),
            "policy": env["policy"], "cold_load_ns": env["cold_load_ns"], "startup": env["startup"],
            "load_stats": env["load_stats"], "peak_logical_kv_bytes": max(
                step["memory"]["logical_kv_used_bytes"] for step in steps)}


def audit(root, partial):
    contract = load(root / "benchmark_contract.json")
    manifest_path = root / "workload_manifest.json"
    manifest = load(manifest_path)
    locked = load(root / "assets.lock.json")
    require(contract["settings"] == load(CONFIG), "benchmark settings differ from the locked configuration")
    require(contract["workload_manifest_sha256"] == backend.digest(manifest_path) and
            contract["model_sha256"] == locked["model"]["files"]["model.safetensors"]["sha256"] ==
            "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
            "benchmark workload or pinned checkpoint hash changed")
    report_rows = manifest["splits"]["reporting"]["rows"]
    report_lengths = {row["id"]: row["token_count"] for row in report_rows}
    require(len(report_lengths) == 512, "reporting manifest is incomplete")
    shape_pairs = [f"shape-{p}-c{n}" for p, n in SHAPES]
    natural_pairs = [f"natural-s{s}" for s in SEEDS]
    pressure = [f"pressure-{p}-{case}-resident" for p in POOLS for case in CASES]
    expected = {f"{pair}-{mode}" for pair in shape_pairs + natural_pairs for mode in MODES}
    expected.update([*pressure, "calibration-eager"])
    captured = {path.parent.name: audit_run(path.parent, contract) for path in sorted(root.glob("*/summary.json"))
                if "-previous-" not in path.parent.name}
    require(not (captured.keys() - expected), "unknown run IDs")
    missing = sorted(expected - captured.keys())
    require(partial or not missing, f"missing locked results: {missing}")
    require(len({run["module_sha256"] for run in captured.values()}) <= 1, "the compiled module changed between runs")
    index = records(root / "run_index.jsonl")
    if not partial:
        completions = {r["run"]: r for r in index if r["status"] == "complete"}
        require(completions.keys() == captured.keys() and all(
            entry["completed"] == captured[run]["summary"]["completed"] for run, entry in completions.items()),
            "run index does not reconcile with completed run summaries")

    calibration_path = root / "calibration.json"
    calibration = load(calibration_path) if calibration_path.is_file() else None
    if calibration:
        cal = captured["calibration-eager"]["summary"]
        require(cal["completed"] == 64 and cal["warmup"]["completed"] == 8 and
                calibration["mu"] == cal["completed_per_s"] and
                calibration["arrival_rate"] == .7 * cal["completed_per_s"] and
                calibration["request_timeout_s"] == max(120, 10 * cal["latency_p95_ns"] / 1e9),
                "calibration rate or timeout was not locked to the completed development run")

    natural_order = [f"{pair}-{mode}" for i, pair in enumerate(natural_pairs)
                     for mode in (MODES if i % 2 == 0 else MODES[::-1])]
    completed_natural = [r["run"] for r in index if r["status"] == "complete" and r["run"].startswith("natural-")]
    require(completed_natural == natural_order[:len(completed_natural)], "natural mode order changed between seeds")
    for seed, pair in zip(SEEDS, natural_pairs, strict=True):
        for mode in MODES:
            name = f"{pair}-{mode}"
            if name not in captured:
                continue
            require(calibration is not None, f"{name}: missing frozen calibration")
            run = captured[name]
            arrival_file = load(root / f"arrivals-{seed}.json")
            arrivals = arrival_file["arrival_ns_from_start"]
            require(arrival_file["seed"] == seed and arrival_file["arrival_rate"] == calibration["arrival_rate"] and
                    arrivals == arrival_trace(report_rows, seed=seed, rate=calibration["arrival_rate"]) and
                    run["policy"].get("timeout") == calibration["request_timeout_s"],
                    f"{name}: arrival RNG, rate or timeout differed from the frozen workload")
            require(run["requests"].keys() == report_lengths.keys() == arrivals.keys() and all(
                r["arrival_ns"] == arrivals[r["id"]] and r["prompt_tokens"] == report_lengths[r["id"]] and
                (r["status"] != "completed" or r["generated_tokens"] == 32) for r in run["requests"].values()),
                f"{name}: scheduled arrival trace changed")

    measured = {}
    for pair in shape_pairs + natural_pairs:
        if not all(f"{pair}-{mode}" in captured for mode in MODES):
            continue
        a, b = (captured[f"{pair}-{mode}"] for mode in MODES)
        ids = a["requests"].keys()
        require(ids == b["requests"].keys(), f"{pair}: mismatched inputs")
        if pair in shape_pairs:
            size = int(pair.split("-")[1])
            require(len(ids) == 16 and all(r["prompt_tokens"] == size and r["generated_tokens"] == 32
                                          and r["status"] == "completed"
                                          for run in (a, b) for r in run["requests"].values()),
                    f"{pair}: shape measurement missed the contract")
            require(a["schedule_sha256"] == b["schedule_sha256"], f"{pair}: controlled step schedule differed")
        for key in ids:
            require(a["requests"][key]["prompt_tokens"] == b["requests"][key]["prompt_tokens"],
                    f"{pair}: prompt length changed")
        valid = all(run["summary"]["valid_main_comparison"] for run in (a, b))
        measured[pair] = {
            "valid_latency_pair": valid,
            "identical_full_outputs": sum(a["requests"][i]["generated_ids"] == b["requests"][i]["generated_ids"]
                                          and a["requests"][i]["status"] == b["requests"][i]["status"] == "completed"
                                          for i in ids),
            "resident_minus_eager": {field: (b["summary"][field] - a["summary"][field]) if valid else None
                                     for field in ("ttft_p50_ns", "latency_p50_ns", "generated_tokens_per_s",
                                                   "completed_per_s")},
        }

    for name in pressure:
        if name not in captured:
            continue
        this = captured[name]["requests"]
        reference_name = f"pressure-192-{name.split('-')[2]}-resident"
        if reference_name not in captured:
            continue
        roomy = captured[reference_name]["requests"]
        all_finished = captured.get("pressure-192-finish-resident", {}).get("requests")
        require(len(this) == 32 and this.keys() == roomy.keys(), f"{name}: incomplete pressure workload")
        for index, key in enumerate(sorted(this), 1):
            selected = "-cancel-" in name and index % 4 == 0
            r = this[key]
            require(r["status"] == ("cancelled" if selected else "completed") and
                    r["generated_tokens"] == (8 if selected else 128) and r["prompt_tokens"] == 256 and
                    r["generated_ids"] == roomy[key]["generated_ids"], f"{name}: bad pressure outcome {key}")
            if all_finished:
                require(r["generated_ids"] == all_finished[key]["generated_ids"][:r["generated_tokens"]],
                        f"{name}: output diverged from the uninterrupted roomy run for {key}")
        if name.startswith("pressure-12-"):
            require(captured[name]["summary"]["preemptions"] > 0 and
                    captured[name]["summary"]["recomputed_tokens"] > 0, f"{name}: no preemption/recomputation")

    natural = {}
    if calibration:
        for mode in MODES:
            spread = [captured[f"{pair}-{mode}"]["summary"]["ttft_p95_ns"] for pair in natural_pairs
                      if f"{pair}-{mode}" in captured]
            valid = all(pair in measured and measured[pair]["valid_latency_pair"] for pair in natural_pairs)
            sorted_tails = sorted(value for value in spread if value is not None)
            natural[mode] = {"valid_all_seeds": valid, "median_run_p95_ns": median(spread) if valid else None,
                             "spread_run_p95_ns": value_range(sorted_tails)}

    return {"passed": not missing, "missing": missing, "contract": contract,
            "calibration": calibration, "natural": natural,
            "matched_pairs": measured,
            "runs": {name: {k: v for k, v in row.items() if k != "requests"} for name, row in captured.items()}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args(argv)
    result = audit(args.results, args.allow_partial)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(f"Audited {len(result['runs'])} runs, {len(result['missing'])} pending")


if __name__ == "__main__":
    main()
