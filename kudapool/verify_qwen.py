"""Compare the native resident Qwen logits with the saved FP32 CPU oracle."""

from array import array
import json
import math

from . import assets, backend
from .plan import CONFIG, make_plan


def comparison(got, ref):
    if len(got) != len(ref):
        raise ValueError("GPU and reference logits have different shapes")
    relative_numerator = 0.0
    relative_denominator = 0.0
    max_error = 0.0
    winner = 0
    best = -math.inf
    for index, (value, target) in enumerate(zip(got, ref, strict=True)):
        if not math.isfinite(value) or not math.isfinite(target):
            raise ValueError(f"nonfinite logit at position {index}")
        error = abs(value - target)
        max_error = max(max_error, error)
        relative_numerator += error * error
        relative_denominator += target * target
        if value > best:
            best, winner = value, index
    return max_error, math.sqrt(relative_numerator / relative_denominator), winner


def check(root, output, *, limit=None, steps=16):
    from time import perf_counter_ns

    reference_root = root / "reference"
    evidence = json.loads((reference_root / "reference.json").read_text(encoding="utf-8"))
    workload = root / "workloads" / "workload_manifest.json"
    if backend.digest(workload) != evidence["workload_manifest_sha256"]:
        raise ValueError("workload manifest changed since the reference run")
    logits_path = reference_root / evidence["replay"]["logits"]
    if backend.digest(logits_path) != evidence["replay"]["logits_sha256"]:
        raise ValueError("CPU reference logits changed")
    locked = assets.verify(root)["model"]
    if (evidence["model_revision"] != locked["revision"] or
            evidence["checkpoint_sha256"] != locked["files"]["model.safetensors"]["sha256"]):
        raise ValueError("reference model differs from pinned Qwen checkpoint")
    settings = json.loads(CONFIG.read_text(encoding="utf-8"))
    modules = backend.load(settings["backend"])
    core = modules["_torch"]
    identity = backend.identify(settings["backend"], modules)

    from vllm.engine.block_manager import BlockManager
    from vllm.engine.scheduler import ScheduledEntry
    from vllm.engine.sequence import Sequence
    from vllm.model_executor.loader import load_model
    from vllm.model_executor.resident import ResidentModel
    from vllm.sampling_params import SamplingParams

    model_path = root / locked["path"]
    memory_plan = make_plan(settings, model_path)
    start = perf_counter_ns()
    cfg, weights = load_model(model_path)
    output.mkdir(parents=True, exist_ok=True)
    stats = []
    model = ResidentModel(cfg, weights, settings, memory_plan)
    cold_load_ns = perf_counter_ns() - start
    vocab = model.cfg.n_vocab
    total_bytes = vocab * 4
    selected = evidence["prompts"] if limit is None else evidence["prompts"][:limit]
    if len(selected) != (32 if limit is None else limit):
        raise ValueError("oracle does not contain the expected number of prompts")
    token_checks = []
    try:
        with logits_path.open("rb") as raw, (output / "qwen_logits.jsonl").open("w", encoding="utf-8") as out:
            for idx, row in enumerate(selected):
                bm = BlockManager(model.num_blocks, model.block_size, copy_block=model.copy_block)
                prompt = row["input_ids"]
                continuation = row["continuation_ids"][:steps]
                seq = Sequence(idx, row["id"], prompt, SamplingParams(temperature=0, ignore_eos=True))
                bm.allocate_prompt(seq, len(prompt))
                slots = [(seq.block_table[p // model.block_size], p % model.block_size)
                         for p in range(len(prompt))]
                entry = ScheduledEntry(seq, prompt, list(range(len(prompt))), slots, True)
                core._arena_set_kv_used(bm.num_used * model.block_bytes)
                raw.seek(row["logits_byte_offset"])
                for i, target in enumerate(continuation):
                    reference = array("f", raw.read(total_bytes))
                    resident = array("f", model.execute_logits([entry]))
                    max_error, l2, top = comparison(resident, reference)
                    before = model.last_step["memory_before"]
                    after = model.last_step["memory_after"]
                    for category in ("weights", "kv", "workspace"):
                        if after["h2d_bytes"][category] != before["h2d_bytes"][category]:
                            raise RuntimeError(f"unexpected {category} upload during CUDA forward")
                    if after["cpu_fallback_count"] != 0:
                        raise RuntimeError("CPU fallback occurred in resident inference")
                    item = {"id": row["id"], "step": i, "relative_l2": l2,
                            "max_abs": max_error, "reference_top1": target, "cuda_top1": top,
                            "reference_top1_top2_margin": row["top1_top2_margins"][i]}
                    stats.append(item)
                    print(json.dumps(item), file=out, flush=True)
                    seq.num_computed_tokens += len(entry.token_ids)
                    if i + 1 < len(continuation):
                        seq.tokens.append(target)
                        entry = ScheduledEntry(seq, [target], [seq.num_computed_tokens],
                                               bm.append_slots(seq), False)
                        core._arena_set_kv_used(bm.num_used * model.block_bytes)
                bm.free(seq)
                core._arena_set_kv_used(0)
                if idx == 0:
                    # Exercise normal GPU sampling without downloading logits.
                    fresh = Sequence(idx, row["id"], prompt, SamplingParams(temperature=0))
                    bm.allocate_prompt(fresh, len(prompt))
                    slots = [(fresh.block_table[p // model.block_size], p % model.block_size)
                             for p in range(len(prompt))]
                    sampled = model.execute_greedy([ScheduledEntry(
                        fresh, prompt, list(range(len(prompt))), slots, True)])[0]
                    sample_stats = model.last_step
                    before, after = (sample_stats[k] for k in ("memory_before", "memory_after"))
                    copied = {k: after["d2h_bytes"][k] - before["d2h_bytes"][k]
                              for k in after["d2h_bytes"]}
                    if sum(copied.values()) != 4 or copied["metadata"] != 4:
                        raise RuntimeError("greedy decode downloaded data other than its token ID")
                    bm.free(fresh)
                    token_checks.append({
                        "id": row["id"], "cuda_sample": sampled,
                        "expected": continuation[0], "transfer": sample_stats,
                    })
                print(f"{idx + 1}/{len(selected)} {row['id']}", flush=True)
    finally:
        model.close()
        core._backend_close()
    summary = {
        "identity": identity, "prompts": len(selected), "device": "cuda-host",
        "logits_checked": len(stats), "relative_l2_max": max(x["relative_l2"] for x in stats),
        "steps_per_prompt": steps,
        "max_abs": max(x["max_abs"] for x in stats),
        "top1_agreement": sum(x["cuda_top1"] == x["reference_top1"] for x in stats),
        "startup": model.startup, "load_stats": model.load_stats, "cold_load_ns": cold_load_ns,
        "greedy_checks": token_checks,
        "reference_sha256": evidence["replay"]["logits_sha256"],
    }
    summary["passed"] = summary["relative_l2_max"] <= 1e-3 and summary["max_abs"] <= 1e-2
    (output / "qwen_correctness.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("passed", "prompts", "logits_checked",
                                              "relative_l2_max", "max_abs", "top1_agreement")}))
    return summary["passed"]
