"""Run the locked matched KudaPool workloads and retain raw observations."""

import argparse
from dataclasses import dataclass, field
import json
from math import ceil
import os
from pathlib import Path
import platform
import random
from subprocess import SubprocessError
from time import monotonic_ns, sleep

from . import assets, backend
from .plan import CONFIG
from .runtime import load_engine

SECOND = 1_000_000_000


@dataclass
class Request:
    id: str
    ids: list
    max_tokens: int
    cancel_after: int = 0
    arrival_ns: int = 0
    submit_ns: int = 0
    scheduled_ns: int = 0
    first_token_ns: int = 0
    completed_ns: int = 0
    tokens: list = field(default_factory=list)
    token_ns: list = field(default_factory=list)
    preemptions: int = 0
    recomputed: int = 0
    status: str = "pending"
    reason: str = ""


def write_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def append(out, value):
    out.write(json.dumps(value, separators=(",", ":")) + "\n")
    out.flush()


def percentile(samples, p):
    ordered = sorted(samples)
    return ordered[max(0, ceil(len(ordered) * p) - 1)] if ordered else None


def value_range(samples):
    return [min(samples), max(samples)] if samples else None


def artifact_row(request, origin):
    timestamps = ("arrival_ns", "submit_ns", "scheduled_ns", "first_token_ns", "completed_ns")
    row = {key: getattr(request, key) - origin if getattr(request, key) else None
           for key in timestamps}
    row.update({
        "id": request.id, "status": request.status, "reason": request.reason,
        "prompt_tokens": len(request.ids), "generated_tokens": len(request.tokens),
        "generated_ids": request.tokens, "preemptions": request.preemptions,
        "recomputed_tokens": request.recomputed,
        "token_ns": [ns - origin for ns in request.token_ns],
        "inter_token_ns": [b - a for a, b in zip(request.token_ns, request.token_ns[1:])],
    })
    row["queue_wait_ns"] = request.scheduled_ns - request.arrival_ns if request.scheduled_ns else None
    row["ttft_ns"] = request.first_token_ns - request.arrival_ns if request.first_token_ns else None
    row["latency_ns"] = request.completed_ns - request.arrival_ns
    return row


def copy_deltas(before, after):
    return {k: {category: after[k][category] - count for category, count in before[k].items()}
            for k in ("h2d_bytes", "d2h_bytes", "d2d_bytes", "h2d_calls", "d2h_calls", "d2d_calls")}


def run_phase(engine, requests, *, arrivals=None, window=None, timeout=120, paths=None):
    from vllm.engine.llm_engine import QueueFull
    from vllm.sampling_params import SamplingParams

    origin = monotonic_ns()
    in_use = {}
    by_id = {req.id: req for req in requests}
    queue = iter(requests)
    current = next(queue, None)
    outcomes = []
    durations = []
    launch_count = 0

    def finalize(req, status, now, reason=""):
        req.status, req.completed_ns, req.reason = status, now, reason
        if req.id in engine.requests:
            req.recomputed = engine.requests[req.id].seqs[0].recomputed_tokens
            engine.abort_request(req.id)
        in_use.pop(req.id, None)
        row = artifact_row(req, origin)
        outcomes.append(row)
        if paths:
            append(paths["requests"], row)

    try:
        while current is not None or in_use:
            now = monotonic_ns()
            while current is not None:
                scheduled = origin + arrivals[current.id] if arrivals is not None else now
                if scheduled > now or (window is not None and len(in_use) >= window):
                    break
                req = current
                current = next(queue, None)
                req.arrival_ns = scheduled
                req.submit_ns = monotonic_ns()
                try:
                    engine.add_request(req.id, req.ids, SamplingParams(
                        temperature=0, max_tokens=req.max_tokens, ignore_eos=True))
                except QueueFull as error:
                    finalize(req, "rejected", req.submit_ns, str(error))
                except ValueError as error:
                    finalize(req, "invalid", req.submit_ns, str(error))
                else:
                    req.status = "waiting"
                    in_use[req.id] = req
            for req in list(in_use.values()):
                if now - req.arrival_ns >= timeout * SECOND:
                    finalize(req, "timeout", now, "fixed request timeout elapsed")
            if not in_use:
                if current is not None and arrivals is not None:
                    sleep(max(0, (origin + arrivals[current.id] - monotonic_ns()) / SECOND))
                continue

            start = monotonic_ns()
            emitted = engine.step()
            observed = monotonic_ns()
            durations.append(observed - start)
            launch_count += 1
            ledger = engine.model.last_step
            for item in engine.last_schedule:
                req = by_id[item["request_id"]]
                if not req.scheduled_ns:
                    req.scheduled_ns = start
                req.status = item["stage"]
            for rid in engine.scheduler.last_preemptions:
                by_id[rid].preemptions += 1
                by_id[rid].status = "preempted"

            if paths and ledger and engine.last_schedule:
                before, after = ledger["memory_before"], ledger["memory_after"]
                append(paths["steps"], {
                    "step": launch_count, "start_ns": start - origin, "end_ns": observed - origin,
                    "host_elapsed_ns": observed - start, "cuda_event_ms": ledger["cuda_event_ms"],
                    "rows": ledger["rows"], "requests": engine.last_schedule,
                    "page_owners": engine.last_pages,
                    "preempted": engine.scheduler.last_preemptions,
                    "copies": copy_deltas(before, after),
                    "memory": {key: after[key] for key in (
                        "arena_reserved_bytes", "live_payload_bytes", "live_aligned_bytes",
                        "logical_kv_used_bytes", "kv_reserved_bytes", "device_allocation_count",
                        "cpu_fallback_count")},
                })
                append(paths["allocations"], {
                    "step": launch_count, "time_ns": observed - origin,
                    "arena_reserved_bytes": after["arena_reserved_bytes"],
                    "live_aligned_bytes": after["live_aligned_bytes"],
                    "largest_free_span_bytes": after["largest_free_span_bytes"],
                    "bytes_by_category": after["bytes_by_category"],
                    "pages": engine.block_manager.num_used,
                    "logical_kv_used_bytes": after["logical_kv_used_bytes"],
                })

            for out in emitted:
                req = in_use[out.request_id]
                tokens = out.outputs[0].token_ids
                if len(tokens) != len(req.tokens) + 1:
                    raise RuntimeError("unexpected token emission count")
                if not req.first_token_ns:
                    req.first_token_ns = observed
                req.tokens = list(tokens)
                req.token_ns.append(observed)
                if out.finished:
                    finalize(req, "completed", observed, out.outputs[0].finish_reason)
                elif req.cancel_after and len(tokens) == req.cancel_after:
                    finalize(req, "cancelled", observed, "scheduled cancellation")
    except BaseException as error:
        for req in list(in_use.values()):
            finalize(req, "failed", monotonic_ns(), str(error))
        raise

    now = monotonic_ns()
    completed = [r for r in outcomes if r["status"] == "completed"]
    denominator = (now - origin) / SECOND
    summary = {
        "offered": len(requests), "completed": len(completed),
        "cancelled": sum(r["status"] == "cancelled" for r in outcomes),
        "rejected": sum(r["status"] == "rejected" for r in outcomes),
        "timeouts": sum(r["status"] == "timeout" for r in outcomes),
        "elapsed_s": denominator, "completed_per_s": len(completed) / denominator,
        "generated_tokens": sum(r["generated_tokens"] for r in outcomes),
        "generated_tokens_per_s": sum(r["generated_tokens"] for r in outcomes) / denominator,
        "ttft_p50_ns": percentile([r["ttft_ns"] for r in completed], .5),
        "ttft_range_ns": value_range([r["ttft_ns"] for r in completed]),
        "ttft_p95_ns": percentile([r["ttft_ns"] for r in completed], .95),
        "latency_p95_ns": percentile([r["latency_ns"] for r in completed], .95),
        "latency_p50_ns": percentile([r["latency_ns"] for r in completed], .5),
        "latency_range_ns": value_range([r["latency_ns"] for r in completed]),
        "preemptions": sum(r["preemptions"] for r in outcomes),
        "recomputed_tokens": sum(r["recomputed_tokens"] for r in outcomes),
        "step_p50_ns": percentile(durations, .5), "steps": launch_count,
    }
    return summary


def read_workload(root):
    path = root / "workloads"
    manifest = json.loads((path / "workload_manifest.json").read_text(encoding="utf-8"))
    result = {}
    for name, details in manifest["splits"].items():
        file = path / details["path"]
        if backend.digest(file) != details["sha256"]:
            raise ValueError(f"{name} workload differs from the locked manifest")
        with file.open(encoding="utf-8") as stream:
            result[name] = [json.loads(line) for line in stream]
    return manifest, result


def cases(records, limit):
    return [Request(r["id"], r["token_ids"], limit) for r in records]


def shapes(records, prompt, count, output, *, seed):
    tokens = [token for row in records for token in row["token_ids"]]
    rng = random.Random(seed)
    result = []
    for i in range(count):
        start = rng.randrange(len(tokens))
        ids = (tokens + tokens)[start:start + prompt]
        if len(ids) != prompt:
            raise ValueError("development input shorter than synthetic prompt length")
        result.append(Request(f"synthetic-{prompt}-{i:02d}", ids, output))
    return result


def arrival_trace(rows, *, seed, rate):
    rng = random.Random(seed)
    elapsed = 0.0
    result = {}
    for row in rows:
        elapsed += rng.expovariate(rate)
        result[row["id"]] = round(elapsed * SECOND)
    return result


def sample_gpu():
    return backend.output("nvidia-smi",
        "--query-gpu=temperature.gpu,clocks.sm,clocks.mem,pstate,power.draw", "--format=csv")


def machine_conditions():
    values = {}
    for key, cmd in (
        ("windows_power_scheme", ("powercfg.exe", "/GETACTIVESCHEME")),
        ("ac_power", ("powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                      "(Get-CimInstance -Namespace root/WMI -ClassName BatteryStatus).PowerOnline")),
    ):
        try:
            values[key] = backend.output(*cmd)
        except (OSError, SubprocessError):
            values[key] = None
    return values


def run_case(args, settings, verified, run_id, mode, warm, measured, **policy):
    root = args.output / run_id
    root.mkdir(parents=True, exist_ok=True)
    path = root / "summary.json"
    if path.exists():
        result = json.loads(path.read_text())
        if result.get("finished"):
            print(f"{run_id} ALREADY CAPTURED", flush=True)
            return result
    if any(root.iterdir()):
        prior = root.with_name(f"{root.name}-previous-{monotonic_ns()}")
        root.rename(prior)
        root.mkdir()
    index = args.output / "run_index.jsonl"
    with index.open("a", encoding="utf-8") as log:
        append(log, {"run": run_id, "status": "started", "mode": mode})
    engine = None
    try:
        print(f"{run_id} BUILD AND RUN", flush=True)
        engine, close, environment = load_engine(args.root, settings, mode, tokenizer=False,
                                                 verified=verified)
        environment.update(os=platform.platform(), gpu_before=sample_gpu(), settings=settings,
                           warmup_requests=len(warm), policy={k: v for k, v in policy.items()
                                                              if k != "arrivals"})
        environment["machine_conditions"] = args.machine_conditions
        write_json(root / "environment.json", environment)
        warm_summary = run_phase(engine, warm, window=settings["max_active_requests"])
        if warm_summary["completed"] != len(warm):
            raise RuntimeError("one or more warm-up requests did not complete")
        with (root / "requests.jsonl").open("w", encoding="utf-8") as requests, \
             (root / "steps.jsonl").open("w", encoding="utf-8") as steps, \
             (root / "allocations.jsonl").open("w", encoding="utf-8") as allocations:
            result = run_phase(engine, measured, **policy,
                               paths={"requests": requests, "steps": steps, "allocations": allocations})
        environment["gpu_after"] = sample_gpu()
        write_json(root / "environment.json", environment)
        close()
        engine = None
        result.update(run_id=run_id, mode=mode, finished=True, warmup=warm_summary,
                      valid_main_comparison=(result["offered"] == result["completed"]))
        write_json(path, result)
        with index.open("a", encoding="utf-8") as log:
            append(log, {"run": run_id, "status": "complete", "mode": mode,
                         "completed": result["completed"]})
        print(json.dumps(result), flush=True)
        return result
    except BaseException as error:
        status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        with index.open("a", encoding="utf-8") as log:
            append(log, {"run": run_id, "status": status,
                         "reason": str(error) or type(error).__name__})
        raise
    finally:
        if engine:
            close()


def main(argv):
    base = Path(os.environ.get("KUDAPOOL_DATA", Path.home() / "kudapool-data"))
    parser = argparse.ArgumentParser(prog="python -m kudapool bench", description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--root", type=Path, default=base)
    parser.add_argument("--output", type=Path, default=base / "benchmark")
    parser.add_argument("--suite", choices=("all", "shapes", "natural", "pressure"), default="all")
    args = parser.parse_args(argv)
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    if settings["backend"] != "cuda-host" or settings["prefix_caching"]:
        parser.error("the locked benchmark requires native CUDA with prefix caching disabled")
    args.output.mkdir(parents=True, exist_ok=True)
    args.machine_conditions = machine_conditions()
    verified = assets.verify(args.root)
    manifest, workloads = read_workload(args.root)
    contract = {
        "project_commit": backend.output("git", "rev-parse", "HEAD"),
        "workload_manifest_sha256": backend.digest(args.root / "workloads/workload_manifest.json"),
        "model_sha256": verified["model"]["files"]["model.safetensors"]["sha256"],
        "settings": settings,
    }
    contract_path = args.output / "benchmark_contract.json"
    if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
        parser.error("benchmark output already contains evidence for another source or configuration")
    write_json(contract_path, contract)
    write_json(args.output / "assets.lock.json", verified)
    write_json(args.output / "workload_manifest.json", manifest)
    dev, report = (workloads[s] for s in ("development", "reporting"))

    if args.suite in {"all", "shapes"}:
        for prompt in (128, 512, 1536):
            for n in (1, 4):
                for mode in ("eager", "resident"):
                    run_case(args, settings, verified, f"shape-{prompt}-c{n}-{mode}", mode,
                             shapes(dev, prompt, 4, 32, seed=7),
                             shapes(dev, prompt, 16, 32, seed=27), window=n)

    if args.suite in {"all", "natural"}:
        cal = run_case(args, settings, verified, "calibration-eager", "eager",
                       cases(dev[96:104], 32), cases(dev[:64], 32), window=4)
        if cal["completed"] != 64:
            raise RuntimeError("calibration did not complete all 64 prompts")
        rate = cal["completed_per_s"] * .7
        timeout = max(120, 10 * cal["latency_p95_ns"] / SECOND)
        write_json(args.output / "calibration.json", {"mu": cal["completed_per_s"], "arrival_rate": rate,
                                                      "request_timeout_s": timeout})
        for index, seed in enumerate((7, 17, 27)):
            arrivals = arrival_trace(report, seed=seed, rate=rate)
            write_json(args.output / f"arrivals-{seed}.json", {
                "seed": seed, "arrival_rate": rate, "arrival_ns_from_start": arrivals})
            for mode in (("eager", "resident") if index % 2 == 0 else ("resident", "eager")):
                run_case(args, settings, verified, f"natural-s{seed}-{mode}", mode,
                         cases(dev[104:112], 32), cases(report, 32), arrivals=arrivals,
                         timeout=timeout)

    if args.suite in {"all", "pressure"}:
        for size in (192, 48, 12):
            for cancelled in (False, True):
                requests = shapes(dev, 256, 32, 128, seed=17)
                if cancelled:
                    for req in requests[3::4]:
                        req.cancel_after = 8
                run_case(args, {**settings, "kv_mib": size}, verified,
                         f"pressure-{size}-{'cancel' if cancelled else 'finish'}-resident",
                         "resident", [], requests, window=8)

    return 0
