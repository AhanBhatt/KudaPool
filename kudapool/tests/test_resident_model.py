"""Check tiny resident and eager forwards against the independent upstream oracle."""

from array import array
from math import isfinite, prod
import os
import unittest
from unittest.mock import patch

import _torch
import helpers
import torch
from vllm.config import CacheConfig, SchedulerConfig
from vllm.engine.llm_engine import LLMEngine, QueueFull
from test_engine import IDS, prefill_entry
from vllm.engine.scheduler import ScheduledEntry
from vllm.model_executor.loader import load_model
from vllm.model_executor.resident import ResidentModel, merge_ranges
from vllm.sampling_params import SamplingParams
from vllm.tokenizer import get_tokenizer
from kudapool.plan import layout_plan


def tiny_plan(cfg, weights, backend):
    settings = {
        "backend": backend, "context_tokens": cfg.ctx_len, "page_tokens": 16,
        "max_active_requests": 4, "max_token_rows_per_step": 132,
        "arena_mib": 4, "workspace_mib": 1, "kv_mib": 1, "metadata_mib": 1,
    }
    dimensions = {
        "hidden_size": cfg.n_embd, "vocab_size": cfg.n_vocab, "intermediate_size": cfg.n_ff,
        "num_attention_heads": cfg.n_head, "num_key_value_heads": cfg.n_head_kv,
        "num_hidden_layers": cfg.n_layers,
    }
    return settings, layout_plan(settings, dimensions, {
        name: prod(tensor.shape) * 4 for name, tensor in weights.items()
    })


class ResidentTiny(unittest.TestCase):
    def assert_logits(self, got, expected, atol=0.001, rtol=0):
        self.assertEqual(len(got), len(expected))
        for i, (a, b) in enumerate(zip(got, expected, strict=True)):
            self.assertTrue(isfinite(a) and isfinite(b), i)
            self.assertLessEqual(abs(a - b), atol + rtol * abs(b), (i, a, b))

    def check_modes(self, fixture, style):
        backend = os.environ.get("TEST_BACKEND", "sim")
        outs = {}
        cfg, weights = load_model(fixture)
        settings, plan = tiny_plan(cfg, weights, backend)
        tokens = list(IDS)
        for mode in ("resident", "eager"):
            model = ResidentModel(cfg, weights, settings, plan, mode)
            try:
                self.assertEqual(_torch._backend_info()["backend"], backend)
                bm, seq, entry = prefill_entry(model, tokens, model.num_blocks)
                got = array("f", model.execute_logits([entry]))
                expected = helpers.ref_logits(tokens, rope_style=style)
                self.assert_logits(got, expected)
                before, after = (model.last_step[k] for k in ("memory_before", "memory_after"))
                transfer = after["h2d_bytes"]["weights"] - before["h2d_bytes"]["weights"]
                linear_and_norm = plan["weights"]["unique_fp32_bytes"]
                if "lm_head.weight" in weights:
                    linear_and_norm -= plan["weights"]["embedding_bytes"]
                self.assertEqual(transfer, 0 if mode == "resident" else
                    linear_and_norm + len(set(tokens)) * cfg.n_embd * 4)
                kv_bytes = plan["kv"]["bytes_per_token"] * len(tokens)
                self.assertEqual(
                    after["h2d_bytes"]["kv"] - before["h2d_bytes"]["kv"],
                    0 if mode == "resident" else kv_bytes,
                )
                self.assertEqual(
                    after["d2h_bytes"]["kv"] - before["d2h_bytes"]["kv"],
                    0 if mode == "resident" else kv_bytes,
                )
                self.assertEqual(after["cpu_fallback_count"], 0)
                pid = max(range(len(expected)), key=expected.__getitem__)
                self.assertEqual(model.execute_greedy([entry]), [pid])
                before, after = (model.last_step[k] for k in ("memory_before", "memory_after"))
                if mode == "resident":
                    transfers = {k: after["d2h_bytes"][k] - before["d2h_bytes"][k]
                                 for k in after["d2h_bytes"]}
                    self.assertEqual(transfers["metadata"], 4)
                    self.assertEqual(sum(transfers.values()), 4)
                seq.num_computed_tokens = len(tokens)
                seq.tokens.append(pid)
                decode = ScheduledEntry(seq, [pid], [len(tokens)], bm.append_slots(seq), False)
                decoded = array("f", model.execute_logits([decode]))
                self.assert_logits(decoded, helpers.ref_logits(tokens + [pid], rope_style=style))
                outs[mode] = (got, decoded)
            finally:
                model.close()
        for a, b in zip(outs["resident"], outs["eager"], strict=True):
            self.assert_logits(a, b, 1e-4, 1e-4)
        self.assertTrue(all(t.device == torch.device("cpu") for t in weights.values()))

    def test_neox_prefill_decode_matches_python_oracle(self):
        self.check_modes(helpers.NPZ, "neox")

    def test_pair_prefill_decode_matches_python_oracle(self):
        self.check_modes(helpers.GGUF, "pair")

    def test_byte_range_merging(self):
        self.assertEqual(merge_ranges([(1, 4, 4), (1, 0, 6), (1, 16, 1), (2, 0, 4)]),
                         [(1, 0, 8), (1, 16, 1), (2, 0, 4)])

    def test_initialization_allocation_failures_roll_back(self):
        backend = os.environ.get("TEST_BACKEND", "sim")
        cfg, weights = load_model(helpers.NPZ)
        cfg.tie_embeddings = True
        del weights["lm_head.weight"]
        settings, plan = tiny_plan(cfg, weights, backend)
        weight = _torch._resident_weight
        reserve = _torch._arena_alloc
        threshold = len(weights) + 3  # Weight storage, KV, workspace and metadata.
        for ordinal in range(1, threshold + 1):
            with self.subTest(allocation=ordinal):
                count = 0

                def allocate(fn, *args):
                    nonlocal count
                    count += 1
                    if count == ordinal:
                        raise MemoryError("injected initialization allocation failure")
                    return fn(*args)

                with (patch.object(_torch, "_resident_weight", side_effect=lambda t: allocate(weight, t)),
                      patch.object(_torch, "_arena_alloc", side_effect=lambda *a: allocate(reserve, *a)),
                      self.assertRaisesRegex(MemoryError, "injected initialization allocation failure")):
                    ResidentModel(cfg, weights, settings, plan)
                self.assertEqual(count, ordinal)
                with self.assertRaises(RuntimeError):
                    _torch._arena_stats()
                _torch._arena_open(plan["arena_reserved_bytes"])
                try:
                    empty = _torch._arena_stats()
                    self.assertEqual(empty["suballocation_count"], 0)
                    self.assertEqual(empty["free_bytes"], empty["arena_reserved_bytes"])
                finally:
                    _torch._arena_close()
        model = ResidentModel(cfg, weights, settings, plan)
        try:
            self.assertEqual(len(model.allocation_map()), threshold)
            self.assertEqual(model.w["lm_head.weight"], model.w["embed_tokens.weight"])
        finally:
            model.close()

    def test_engine_generation_limits_and_cancel(self):
        backend = os.environ.get("TEST_BACKEND", "sim")
        cfg, weights = load_model(helpers.NPZ)
        settings, plan = tiny_plan(cfg, weights, backend)
        model = ResidentModel(cfg, weights, settings, plan)
        try:
            engine = LLMEngine(model, get_tokenizer(helpers.NPZ, cfg.arch),
                               CacheConfig(num_blocks=model.num_blocks),
                               SchedulerConfig(max_num_seqs=1, max_num_batched_tokens=128,
                                               max_queued_requests=1))
            params = SamplingParams(temperature=0, max_tokens=3, ignore_eos=True)
            with self.assertRaisesRegex(ValueError, "greedy"):
                engine.add_request("penalty", IDS, SamplingParams(temperature=0, top_k=8))
            with self.assertRaisesRegex(ValueError, "context or KV"):
                engine.add_request("length", IDS, SamplingParams(temperature=0, max_tokens=cfg.ctx_len))
            engine.add_request("active", IDS, params)
            with self.assertRaises(QueueFull):
                engine.add_request("overload", IDS, params)
            first = engine.step()[0].outputs[0].token_ids[0]
            expected = helpers.ref_logits(IDS, rope_style="neox")
            self.assertEqual(first, max(range(len(expected)), key=expected.__getitem__))
            engine.add_request("waiting", IDS, params)
            engine.abort_request("waiting")
            self.assertTrue(engine.has_unfinished_requests())
            self.assertGreater(_torch._arena_stats()["logical_kv_used_bytes"], 0)
            engine.abort_request("active")
            self.assertFalse(engine.has_unfinished_requests())
            self.assertEqual(_torch._arena_stats()["logical_kv_used_bytes"], 0)
        finally:
            model.close()

    def test_prefix_cow_keeps_other_request_page_and_outputs(self):
        backend = os.environ.get("TEST_BACKEND", "sim")
        cfg, weights = load_model(helpers.NPZ)
        settings, plan = tiny_plan(cfg, weights, backend)
        model = ResidentModel(cfg, weights, settings, plan)
        try:
            engine = LLMEngine(model, get_tokenizer(helpers.NPZ, cfg.arch),
                               CacheConfig(num_blocks=model.num_blocks, enable_prefix_caching=True),
                               SchedulerConfig(max_num_seqs=4, max_num_batched_tokens=128))
            ids = (list(IDS) * 7)[:32]
            params = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True)
            engine.add_request("parent", ids, params)
            engine.step()
            parent = engine.requests["parent"].seqs[0]
            before = list(parent.block_table)
            engine.add_request("child", ids, params)
            outs = {out.request_id: out for out in engine.step()}
            child = engine.requests["child"].seqs[0]
            self.assertEqual(parent.block_table[:2], before)
            self.assertEqual(child.block_table[0], before[0])
            self.assertNotEqual(child.block_table[1], before[1])
            self.assertEqual(_torch._arena_stats()["d2d_bytes"]["kv"], model.block_bytes)
            self.assertEqual(outs["parent"].outputs[0].token_ids[:1],
                             outs["child"].outputs[0].token_ids)
            while engine.has_unfinished_requests():
                engine.step()
            pa = engine._output(engine.requests["parent"])
            ch = engine._output(engine.requests["child"])
            self.assertEqual(pa.outputs[0].token_ids, ch.outputs[0].token_ids)
            self.assertEqual(_torch._arena_stats()["logical_kv_used_bytes"], 0)
        finally:
            model.close()
