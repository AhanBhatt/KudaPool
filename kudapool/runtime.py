"""Load the pinned host runtime on the calling thread."""

import json
from pathlib import Path

from . import assets, backend
from .plan import make_plan


class QwenTokenizer:
    """The pinned Rust tokenizer and its original chat template."""

    bos_id = None

    def __init__(self, model_path):
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from tokenizers import Tokenizer

        self.core = Tokenizer.from_file(str(model_path / "tokenizer.json"))
        model = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
        gen = json.loads((model_path / "generation_config.json").read_text(encoding="utf-8"))
        tok = json.loads((model_path / "tokenizer_config.json").read_text(encoding="utf-8"))
        self.eos_id = model["eos_token_id"]
        eos = gen["eos_token_id"]
        self.eos_ids = frozenset(eos if isinstance(eos, list) else [eos])
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        self.template = env.from_string(tok["chat_template"])

    def chat(self, messages, add_generation_prompt=True):
        if (not messages or
                any(m["role"] not in {"system", "user", "assistant"} for m in messages)):
            raise ValueError("resident chat supports system, user and assistant roles")
        return self.template.render(messages=messages, add_generation_prompt=add_generation_prompt,
                                    tools=None)

    def encode(self, text, add_bos=False):
        return self.core.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.core.decode(list(ids), skip_special_tokens=True)


def load_engine(data_root, settings, mode="resident", tokenizer=True, verified=None):
    """Return an engine plus device provenance. close() must run on this thread."""
    from time import perf_counter_ns

    source = verified or assets.verify(data_root)
    model_path = Path(data_root) / source["model"]["path"]
    plan = make_plan(settings, model_path)
    if not plan["accepted"]:
        raise ValueError("; ".join(plan["rejection_reasons"]))
    modules = backend.load(settings["backend"])
    core = modules["_torch"]
    model = None
    start = perf_counter_ns()
    try:
        identity = backend.identify(settings["backend"], modules)
        from vllm.config import CacheConfig, SchedulerConfig
        from vllm.engine.llm_engine import LLMEngine
        from vllm.model_executor.loader import load_model
        from vllm.model_executor.resident import ResidentModel
        from vllm.model_executor.device_ranges import device_range

        with device_range("model load"):
            cfg, weights = load_model(model_path)
            model = ResidentModel(cfg, weights, settings, plan, mode)
        tok = QwenTokenizer(model_path) if tokenizer else OutputTokenizer(model_path)
        model.eos_ids = tok.eos_ids
        engine = LLMEngine(
            model, tok,
            CacheConfig(block_size=model.block_size, num_blocks=model.num_blocks,
                        enable_prefix_caching=settings["prefix_caching"]),
            SchedulerConfig(max_num_seqs=settings["max_active_requests"],
                            max_num_batched_tokens=settings["prefill_tokens_per_step"],
                            max_queued_requests=settings["max_queued_requests"]),
        )
        arena_map = model.allocation_map()
        if (sum(row["aligned_bytes"] for row in arena_map) != model.load_stats["live_aligned_bytes"] or
                len(arena_map) != model.load_stats["suballocation_count"]):
            raise RuntimeError("arena allocation map does not reconcile with the runtime ledger")
    except BaseException:
        try:
            if model:
                model.close()
        finally:
            core._backend_close()
        raise

    def close():
        try:
            model.close()
        finally:
            core._backend_close()

    return engine, close, {
        "backend": identity, "cold_load_ns": perf_counter_ns() - start,
        "startup": model.startup, "load_stats": model.load_stats,
        "arena_map": arena_map, "plan": plan, "mode": mode,
    }


class OutputTokenizer:
    """Token-ID workloads do not spend engine time decoding text."""

    def __init__(self, model_path):
        cfg = json.loads((model_path / "generation_config.json").read_text(encoding="utf-8"))
        eos = cfg["eos_token_id"]
        self.eos_ids = frozenset(eos if isinstance(eos, list) else [eos])
        self.eos_id = next(iter(self.eos_ids))

    @staticmethod
    def decode(ids):
        return ""
