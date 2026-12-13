"""Render the audited measurements as a readable Markdown results summary."""

import argparse
from pathlib import Path

from .audit_results import MODES, SEEDS, SHAPES
from .report import load


def ms(value):
    return "—" if value is None else f"{value / 1e6:,.2f}"


def interval(values):
    return "—" if values is None else "–".join(map(ms, values))


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows), ""]


def render(audit):
    runs, matched = audit["runs"], audit["matched_pairs"]
    lines = ["# KudaPool benchmark results", "",
             "Qwen2.5-0.5B-Instruct in FP32 on the RTX 5070 Laptop GPU. "
             "Generation uses one owner thread with synchronous CUDA launches. "
             "These application timings were recorded without the profiler.", "",
             "Throughput divides generated tokens or completed requests by the wall time of the measured phase. "
             "That phase includes engine waiting and writing request records.", "",
             f"Benchmark source `{audit['contract']['project_commit']}`.", ""]
    if audit["missing"]:
        lines.extend([f"Partial capture with {len(audit['missing'])} runs pending.", ""])

    lines.extend(["## Synthetic shape sweep", "",
                  "Each cell has 16 measured requests after four warm-ups. Each request generates 32 tokens. "
                  "Times are in milliseconds. The ranges are minima and maxima.", ""])
    shape_rows = []
    for prompt, active in SHAPES:
        for mode in MODES:
            name = f"shape-{prompt}-c{active}-{mode}"
            if name not in runs:
                continue
            row = runs[name]["summary"]
            shape_rows.append([prompt, active, mode, ms(row["ttft_p50_ns"]), interval(row["ttft_range_ns"]),
                               ms(row["latency_p50_ns"]), interval(row["latency_range_ns"]),
                               f"{row['generated_tokens_per_s']:.3f}", f"{row['completed_per_s']:.3f}",
                               ms(runs[name]["cold_load_ns"])])
    lines.extend(table(["Input tokens", "Active cap", "Mode", "TTFT p50", "TTFT range", "Latency p50",
                        "Latency range", "Tokens/s", "Requests/s", "Cold load (ms)"], shape_rows))
    if pairs := [p for name, p in matched.items() if name.startswith("shape-")]:
        equal = sum(p["identical_full_outputs"] for p in pairs)
        lines.extend([f"Exact generated token sequences agree for {equal} of {16 * len(pairs)} matched requests.", ""])

    if capture := runs.get("shape-128-c1-resident"):
        ledger, device = capture["load_stats"], capture["startup"]
        weights = ledger["bytes_by_category"]["weights"]
        budget = ledger["arena_reserved_bytes"]
        live = ledger["live_aligned_bytes"]
        lines.extend(["## Memory accounting", "",
                      f"At model load the runtime reserved {budget:,} bytes, with {live:,} live aligned bytes "
                      f"across {ledger['suballocation_count']} suballocations. The weights occupy "
                      f"{weights:,} bytes. KudaPool's pre-reservation CUDA snapshot reported "
                      f"{device['device_free_before_reserve']:,} whole-device free bytes out of "
                      f"{device['device_total_bytes']:,} total bytes. The device snapshot includes "
                      "usage outside the runtime-owned arena.", ""])

    if calibration := audit["calibration"]:
        lines.extend(["## Dolly arrival trace", "",
                      f"The 64-request eager calibration completed {calibration['mu']:.4f} requests/s. "
                      f"Each replay offered {calibration['arrival_rate']:.4f} requests/s with a "
                      f"{calibration['request_timeout_s']:g}-second timeout. Each seed replays 512 prompts. "
                      "Engine latency includes waiting from scheduled arrival and excludes tokenization. "
                      "Both modes use the same recorded arrivals and scheduling policy. Effective batches "
                      "can differ as requests finish at different times. "
                      "Latency samples use completed requests. The offered, rejected, and timed-out counts "
                      "cover every arrival.", ""])
        natural_rows = []
        for seed in SEEDS:
            for mode in MODES:
                name = f"natural-s{seed}-{mode}"
                if name not in runs:
                    continue
                s = runs[name]["summary"]
                natural_rows.append([seed, mode, f"{s['completed']}/{s['offered']}", s["rejected"], s["timeouts"],
                                     ms(s["ttft_p50_ns"]), ms(s["ttft_p95_ns"]), ms(s["latency_p50_ns"]),
                                     ms(s["latency_p95_ns"]), f"{s['generated_tokens_per_s']:.3f}",
                                     f"{s['completed_per_s']:.3f}", ms(runs[name]["cold_load_ns"])])
        lines.extend(table(["Seed", "Mode", "Completed", "Rejected", "Timed out", "TTFT p50 (ms)",
                            "TTFT p95 (ms)", "Latency p50 (ms)", "Latency p95 (ms)", "Tokens/s", "Requests/s",
                            "Cold load (ms)"],
                           natural_rows))
        tails = audit["natural"]
        if all(tails[mode]["valid_all_seeds"] for mode in MODES):
            lines.extend(table(["Mode", "Median of run TTFT p95 (ms)", "Run TTFT p95 range (ms)"],
                               [[mode, ms(tails[mode]["median_run_p95_ns"]),
                                 interval(tails[mode]["spread_run_p95_ns"])] for mode in MODES]))
        elif not audit["missing"]:
            lines.extend(["The natural matrix is an overload result. The primary latency comparison "
                          "requires full completion in all six replays.", ""])

    pressure = []
    for name, result in sorted(runs.items()):
        if name.startswith("pressure-"):
            _, pool, scenario, _ = name.split("-")
            s = result["summary"]
            pressure.append([int(pool), scenario, s["completed"], s["cancelled"], s["preemptions"],
                             s["recomputed_tokens"], result["peak_logical_kv_bytes"] // (1 << 10)])
    if pressure:
        lines.extend(["## KV capacity pressure", "",
                      "The runtime arena remains 4,096 MiB. The test varies the KV pool inside it. "
                      "The audit compares completed continuations and cancelled prefixes with the roomy run.", ""])
        lines.extend(table(["KV pool (MiB)", "Scenario", "Completed", "Cancelled", "Preemptions",
                            "Recomputed tokens", "Peak logical KV (KiB)"], sorted(pressure)))

    regressions = []
    for name, pair in matched.items():
        if not pair["valid_latency_pair"]:
            continue
        a, b = (runs[f"{name}-{mode}"]["summary"] for mode in MODES)
        latency_fields = [("median TTFT", "ttft_p50_ns"), ("median latency", "latency_p50_ns")]
        if name.startswith("natural-"):
            latency_fields.extend([("TTFT p95", "ttft_p95_ns"), ("latency p95", "latency_p95_ns")])
        for label, field in latency_fields:
            if b[field] > a[field]:
                regressions.append([name, label, f"{ms(a[field])} ms", f"{ms(b[field])} ms"])
        for label, field in (("generated tokens/s", "generated_tokens_per_s"), ("requests/s", "completed_per_s")):
            if b[field] < a[field]:
                regressions.append([name, label, f"{a[field]:.4f}", f"{b[field]:.4f}"])
        eager, resident = (runs[f"{name}-{mode}"]["cold_load_ns"] for mode in MODES)
        if resident > eager:
            regressions.append([name, "cold load", f"{ms(eager)} ms", f"{ms(resident)} ms"])
    lines.extend(["## Cases where a resident metric moved in the slower direction", ""])
    if regressions:
        lines.extend(table(["Pair", "Metric", "Eager", "Resident"], regressions))
        lines.extend(["These are observed differences. Natural replay throughput includes time spent waiting "
                      "for arrivals at the fixed offered load.", ""])
    else:
        lines.extend(["The captured full-completion pairs have no slower resident median latency or throughput.", ""])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(load(args.audit)), encoding="utf-8")


if __name__ == "__main__":
    main()
