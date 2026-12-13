"""Exercise release-only live arena limits and the contextual CUDA baseline."""

import argparse
from array import array
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from time import perf_counter_ns

from . import assets, backend
from .bench import cases, read_workload, run_phase, write_json
from .plan import CONFIG
from .runtime import OutputTokenizer, load_engine


def budgets(root, settings, verified, prompts):
    observed = []
    for mib in (2048, 3072, 4096):
        config = {**settings, "arena_mib": mib}
        try:
            engine, close, info = load_engine(root, config, verified=verified, tokenizer=False)
        except ValueError as error:
            if mib != 2048 or "model reservation needs 2731105792 bytes, arena has 2147483648" not in str(error):
                raise
            observed.append({"arena_mib": mib, "accepted": False, "reason": str(error)})
            continue
        try:
            from _torch import _arena_stats, _backend_info

            if mib == 2048:
                raise RuntimeError("undersized arena admitted Qwen")
            plan, ledger, startup = (info[key] for key in ("plan", "load_stats", "startup"))
            counts = engine.model.allocation_map()
            backend.require(ledger["suballocation_count"] == len(counts) == 293,
                            "unexpected allocation census")
            backend.require(ledger["device_allocation_count"] == 1 and
                            ledger["arena_reserved_bytes"] == mib << 20 and
                            ledger["live_aligned_bytes"] == plan["required_reserved_payload_and_alignment_bytes"],
                            "arena reservation differs from the verified plan")
            backend.require(startup["device_free_before_reserve"] >= (mib + 512) << 20,
                            "post-warmup device headroom was insufficient")
            loaded_free = _backend_info()["device_free_bytes"]
            request = cases(prompts[:1], 2)[0]
            result = run_phase(engine, [request], window=1)
            after = _arena_stats()
            backend.require(result["completed"] == 1 and len(request.tokens) == 2 and
                            after["cpu_fallback_count"] == 0 and after["logical_kv_used_bytes"] == 0,
                            "model did not complete on the device and release its pages")
            engine.model.close()
            released_free = _backend_info()["device_free_bytes"]
            try:
                _arena_stats()
            except RuntimeError as error:
                backend.require("arena is not open" in str(error), "unexpected arena teardown error")
            else:
                raise RuntimeError("arena still open after closing the model")
            observed.append({
                "arena_mib": mib, "accepted": True, "identity": info["backend"],
                "startup": startup, "ledger_loaded": ledger, "ledger_after_inference": after,
                "whole_device_free_loaded_bytes": loaded_free,
                "whole_device_free_after_release_bytes": released_free,
                "prompt_id": request.id, "output_ids": request.tokens, "result": result,
            })
        finally:
            close()
    backend.require(observed[1]["output_ids"] == observed[2]["output_ids"],
                    "greedy token IDs changed across accepted arena sizes")
    return {"passed": True, "budgets": observed}


def fixed_logits(root, settings, verified, prompts):
    oracle = json.loads((root / "reference/reference.json").read_text(encoding="utf-8"))
    selected = oracle["prompts"][:2]
    backend.require(len(selected) == 2 and all(row["id"] == source["id"] and
                    row["input_ids"] == source["token_ids"][:128]
                    for row, source in zip(selected, prompts[:2], strict=True)),
                    "official reference and locked development prompts disagree")
    modes = {}
    for mode in ("resident", "eager"):
        engine, close, info = load_engine(root, settings, mode, tokenizer=False, verified=verified)
        try:
            from vllm.engine.block_manager import BlockManager
            from vllm.engine.scheduler import ScheduledEntry
            from vllm.engine.sequence import Sequence
            from vllm.sampling_params import SamplingParams

            model = engine.model
            captured = []
            for i, row in enumerate(selected):
                prompt = row["input_ids"]
                manager = BlockManager(model.num_blocks, model.block_size, copy_block=model.copy_block)
                seq = Sequence(i, row["id"], prompt, SamplingParams(temperature=0, ignore_eos=True))
                manager.allocate_prompt(seq, len(prompt))
                slots = [(seq.block_table[p // model.block_size], p % model.block_size)
                         for p in range(len(prompt))]
                entry = ScheduledEntry(seq, prompt, list(range(len(prompt))), slots, True)
                for step, target in enumerate(row["continuation_ids"][:3]):
                    logits = model.execute_logits([entry])
                    captured.append((row["id"], step, target, array("f", logits)))
                    if step < 2:
                        seq.num_computed_tokens += len(entry.token_ids)
                        seq.tokens.append(target)
                        entry = ScheduledEntry(seq, [target], [seq.num_computed_tokens],
                                               manager.append_slots(seq), False)
                manager.free(seq)
            modes[mode] = {"identity": info["backend"], "rows": captured}
        finally:
            close()

    comparisons = []
    for eager, resident in zip(modes["eager"]["rows"], modes["resident"]["rows"], strict=True):
        request, step, target, ref = resident
        actual = eager[3]
        backend.require(eager[:3] == resident[:3] and len(actual) == len(ref), "logit schedule differed")
        errors = [abs(a - b) for a, b in zip(actual, ref, strict=True)]
        backend.require(all(isfinite(a) and isfinite(b) and e <= 1e-4 + 1e-4 * abs(b)
                            for a, b, e in zip(actual, ref, errors, strict=True)), "logit tolerance failed")
        winner = max(range(len(ref)), key=ref.__getitem__)
        backend.require(winner == target == max(range(len(actual)), key=actual.__getitem__), "greedy token differed")
        comparisons.append({"id": request, "step": step, "values": len(ref), "max_abs": max(errors),
                            "top1": winner, "eager_sha256": sha256(actual.tobytes()).hexdigest(),
                            "resident_sha256": sha256(ref.tobytes()).hexdigest()})
    return {"passed": True, "identity": {mode: record["identity"] for mode, record in modes.items()},
            "pointwise_atol": 1e-4, "pointwise_rtol": 1e-4, "comparisons": comparisons}


def upstream_policy(root, settings, verified, prompts):
    modules = backend.load(settings["backend"])
    core = modules["_torch"]
    try:
        identity = backend.identify(settings["backend"], modules)
        from vllm.config import CacheConfig, SchedulerConfig
        from vllm.engine.llm_engine import LLMEngine
        from vllm.model_executor.llama import LlamaModel
        from vllm.model_executor.loader import load_model
        from vllm.sampling_params import SamplingParams

        model_path = root / verified["model"]["path"]
        load_started = perf_counter_ns()
        config, weights = load_model(model_path)
        config.ctx_len = settings["context_tokens"]
        model = LlamaModel(config, weights, "kuda")
        del weights
        engine = LLMEngine(model, OutputTokenizer(model_path), CacheConfig(num_blocks=64),
                           SchedulerConfig(max_num_seqs=1, max_num_batched_tokens=128))
        load_ns = perf_counter_ns() - load_started
        rows = []
        params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)
        for row in prompts[:3]:
            launches = core._backend_info()["completed_launches"]
            ids = row["token_ids"][:128]
            start = perf_counter_ns()
            engine.add_request(row["id"], ids, params)
            times = []
            while engine.has_unfinished_requests():
                for output in engine.step():
                    times.append(perf_counter_ns() - start)
            generated = output.outputs[0].token_ids
            completed_launches = core._backend_info()["completed_launches"] - launches
            backend.require(len(generated) == len(times) == 8 and completed_launches > 0,
                            "original policy did not produce eight tokens with native launches")
            rows.append({"id": row["id"], "prompt_tokens": len(ids), "generated_ids": generated,
                         "token_ns": times, "completed_cuda_launches": completed_launches})
            del engine.requests[row["id"]]
        return {
            "passed": True, "path": "Upstream operator and transfer policy with the CUDA adapter",
            "identity": identity, "fp32": True, "cold_load_ns": load_ns,
            "excluded_warmup": rows[0], "measured_requests": rows[1:],
            "scope": "Original hybrid CPU and device operators. No resident arena, CPU fallback ledger or same-kernel attribution.",
        }
    finally:
        core._backend_close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    checks = {"budgets": budgets, "upstream-policy": upstream_policy, "fixed-logits": fixed_logits}
    parser.add_argument("--suite", choices=checks, required=True)
    parser.add_argument("--root", type=Path,
                        default=Path(os.environ.get("KUDAPOOL_DATA", Path.home() / "kudapool-data")))
    args = parser.parse_args(argv)
    settings = json.loads(CONFIG.read_text(encoding="utf-8"))
    verified = assets.verify(args.root)
    _, workloads = read_workload(args.root)
    check = checks[args.suite]
    result = check(args.root, settings, verified, workloads["development"][64:])
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / f"{args.suite}.json", result)
    print(f"{args.suite} passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
