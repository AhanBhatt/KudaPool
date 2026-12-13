"""Run a short matched prefill and decode workload under Nsight Systems."""

import argparse
import json
import os
from pathlib import Path

from . import assets
from .bench import cases, read_workload, run_phase
from .plan import CONFIG


def main(argv):
    root = Path(os.environ.get("KUDAPOOL_DATA", Path.home() / "kudapool-data"))
    parser = argparse.ArgumentParser(prog="python -m kudapool profile", description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--mode", choices=("resident", "eager"), required=True)
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    if settings["backend"] != "cuda-host" or settings["prefix_caching"]:
        parser.error("the matching trace experiment requires CUDA and disables prefix caching")
    output = args.output or args.root / "profiles"
    output.mkdir(parents=True, exist_ok=True)
    os.environ["KUDAPOOL_PROFILE"] = "1"
    verified = assets.verify(args.root)
    _, workload = read_workload(args.root)
    rows = workload["development"]
    warm = cases(rows[96:98], 4)
    measured = cases(rows[104:106], 8)

    from .runtime import load_engine

    engine, close, environment = load_engine(args.root, settings, args.mode,
                                             tokenizer=False, verified=verified)
    from vllm.model_executor.device_ranges import device_range
    try:
        with device_range("warmup"):
            start = run_phase(engine, warm, window=2)
        with device_range("measured generation"):
            with (output / f"{args.mode}-requests.jsonl").open("w", encoding="utf-8") as requests, \
                 (output / f"{args.mode}-steps.jsonl").open("w", encoding="utf-8") as steps, \
                 (output / f"{args.mode}-allocations.jsonl").open("w", encoding="utf-8") as alloc:
                result = run_phase(engine, measured, window=2, paths={
                    "requests": requests, "steps": steps, "allocations": alloc,
                })
    finally:
        close()
    doc = {"environment": environment, "warmup": start, "measured": result}
    (output / f"{args.mode}-profile.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"mode": args.mode, "completed": result["completed"], "steps": result["steps"]}))
    return 0 if result["completed"] == len(measured) and start["completed"] == len(warm) else 1
