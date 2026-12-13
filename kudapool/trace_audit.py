"""Reconcile CUDA transfer events with the annotated measured range."""

import argparse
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


def app_counts(root, mode):
    totals = {value: {} for value in DIRECTIONS.values()}
    with (root / f"{mode}-steps.jsonl").open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            for kind in totals:
                for name, n in row["copies"][kind].items():
                    totals[kind][name] = totals[kind].get(name, 0) + n
    return totals


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args(argv)
    evidence = {}
    for mode in ("eager", "resident"):
        path = args.results / f"{mode}.sqlite"
        if not path.is_file():
            parser.error(f"missing trace {path}")
        with connect(path) as db:
            loading = summarize(db, select_range(db, "weight upload"))
            measured = summarize(db, select_range(db, "measured generation"))
        app = app_counts(args.results, mode)
        if any(measured[k]["bytes"] != sum(app[k].values()) for k in app):
            raise RuntimeError(f"{mode} traced copies do not reconcile with the application ledger")
        if measured["driver_allocations"]:
            raise RuntimeError(f"{mode} makes driver allocations while generating")
        if mode == "resident" and any(app[k][category] for k in app
                                      for category in ("weights", "workspace", "kv")):
            raise RuntimeError("resident generation copied protected tensor classes")
        evidence[mode] = {"weight_upload": loading, "measured": measured, "app_copy_categories": app}
    (args.results / "nsight_summary.json").write_text(json.dumps(evidence, indent=2) + "\n",
                                                     encoding="utf-8")
    print(json.dumps(evidence, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
