"""Reconcile CUDA transfer events with the annotated measured range."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from sqlite3 import connect

DIRECTIONS = {1: "h2d_bytes", 2: "d2h_bytes", 8: "d2d_bytes"}


def select_range(db, name):
    rows = db.execute("""
        SELECT start, end FROM NVTX_EVENTS
        LEFT JOIN StringIds ON textId = id
        WHERE coalesce(text, value) = ? AND end IS NOT NULL
    """, (name,)).fetchall()
    if len(rows) != 1:
        raise ValueError(f"expected one Nsight range named {name!r}, got {len(rows)}")
    return rows[0]


def summarize(db, span):
    copies = db.execute("""
        SELECT copyKind, SUM(bytes), COUNT(*) FROM CUPTI_ACTIVITY_KIND_MEMCPY
        WHERE start >= ? AND end <= ?
        GROUP BY copyKind
    """, span).fetchall()
    result = {value: {"bytes": 0, "calls": 0} for value in DIRECTIONS.values()}
    for kind, count, calls in copies:
        result[DIRECTIONS.get(kind, f"cuda_copy_kind_{kind}")] = {"bytes": count, "calls": calls}
    allocations = db.execute("""
        SELECT value, COUNT(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME
        JOIN StringIds ON nameId = id
        WHERE start >= ? AND end <= ?
        AND (value LIKE 'cuMemAlloc%' OR value LIKE 'cudaMalloc%')
        GROUP BY value
    """, span).fetchall()
    result["driver_allocations"] = dict(allocations)
    result["duration_ns"] = span[1] - span[0]
    return result


def kernel_sequence(db, span):
    return db.execute("""
        SELECT value, gridX, gridY, gridZ, blockX, blockY, blockZ, dynamicSharedMemory
        FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON demangledName = id
        WHERE start >= ? AND end <= ? ORDER BY start, correlationId
    """, span).fetchall()


def app_counts(root, mode):
    totals = {f"{direction}_{kind}": {} for direction in ("h2d", "d2h", "d2d")
              for kind in ("bytes", "calls")}
    schedule = []
    with (root / f"{mode}-steps.jsonl").open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["memory"]["device_allocation_count"] != 1 or row["memory"]["cpu_fallback_count"] != 0:
                raise ValueError(f"{mode} escaped the fixed arena or used CPU fallback")
            schedule.append((row["rows"], row["requests"]))
            for kind in totals:
                for name, n in row["copies"][kind].items():
                    totals[kind][name] = totals[kind].get(name, 0) + n
    with (root / f"{mode}-requests.jsonl").open(encoding="utf-8") as source:
        requests = {r["id"]: (r["status"], r["prompt_tokens"], r["generated_ids"])
                    for r in map(json.loads, source)}
    return totals, schedule, requests


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args(argv)
    evidence = {}
    match = {}
    for mode in ("eager", "resident"):
        path = args.results / f"{mode}.sqlite"
        if not path.is_file():
            parser.error(f"missing trace {path}")
        with connect(path) as db:
            loading = summarize(db, select_range(db, "weight upload"))
            setup = summarize(db, select_range(db, "model load"))
            measured_span = select_range(db, "measured generation")
            measured = summarize(db, measured_span)
            kernels = kernel_sequence(db, measured_span)
        app, schedule, requests = app_counts(args.results, mode)
        for direction in DIRECTIONS.values():
            calls = direction.replace("_bytes", "_calls")
            if (measured[direction]["bytes"] != sum(app[direction].values()) or
                    measured[direction]["calls"] != sum(app[calls].values())):
                raise RuntimeError(f"{mode} traced copies do not reconcile with the application ledger")
        if measured["driver_allocations"]:
            raise RuntimeError(f"{mode} makes driver allocations while generating")
        if sum(setup["driver_allocations"].values()) != 2:
            raise RuntimeError(f"{mode} did not make exactly the warm-up probe and arena allocations")
        if mode == "resident" and any(app[k][category] for k in app
                                      for category in ("weights", "workspace", "kv")):
            raise RuntimeError("resident generation copied protected tensor classes")
        recorded = json.loads((args.results / f"{mode}-profile.json").read_text(encoding="utf-8"))
        weights = recorded["environment"]["plan"]["weights"]
        if loading["h2d_bytes"] != {"bytes": weights["unique_fp32_bytes"], "calls": weights["unique_storages"]}:
            raise RuntimeError(f"{mode} traced weight upload differs from the unique weight census")
        if not kernels or not schedule or not requests:
            raise RuntimeError(f"{mode} missing profiled kernels, step schedule or token outputs")
        match[mode] = (kernels, schedule, requests, recorded["environment"]["backend"]["module_sha256"])
        evidence[mode] = {"weight_upload": loading, "setup": setup, "measured": measured,
                          "app_copy_categories": {k: app[k] for k in DIRECTIONS.values()},
                          "app_copy_calls": {k: v for k, v in app.items() if k.endswith("_calls")}}
    if match["eager"] != match["resident"]:
        raise RuntimeError("profiled modes used different kernels, shapes, schedules, or token outputs")
    kernels, schedule, requests, module_hash = match["resident"]
    evidence["match"] = {"kernels": len(kernels), "steps": len(schedule), "requests": len(requests),
                         "kernel_and_launch_shape_sha256": sha256(json.dumps(kernels).encode()).hexdigest(),
                         "module_sha256": module_hash}
    (args.results / "nsight_summary.json").write_text(json.dumps(evidence, indent=2) + "\n",
                                                     encoding="utf-8")
    print(json.dumps(evidence, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
